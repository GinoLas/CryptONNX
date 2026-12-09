import onnx
import onnx_graphsurgeon as gs
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives import hashes
import hmac
import hashlib
import secrets
import base64
 
class ONNXEncryptor:
    def __init__(self, key_hex: str, hmac_key_hex: str):
        self.key = bytes.fromhex(key_hex)
        self.hmac_key = bytes.fromhex(hmac_key_hex)
        self.key_hex = key_hex
        self.hmac_key_hex = hmac_key_hex
        self.backend = default_backend()
        self.mod = [
            0x69, 0xef, 0x70, 0x5d, 0xcd, 0xf5, 0x15, 0xb5, 0x6b, 0xa2, 0xcd, 0x2b,
            0x76, 0x3c, 0x6e, 0xdc, 0x13, 0x07, 0x6a, 0x09, 0x80, 0xe2, 0x2a, 0x24,
            0xc2, 0xb0, 0x32, 0x36, 0x67, 0x1b, 0x1d, 0xf2, 0xaa, 0xf9, 0xd4, 0xeb,
            0xc6, 0xf0, 0x3c, 0xe5, 0x94, 0x85, 0xd9, 0xc8, 0xa4, 0x79, 0x35, 0x77,
            0x38, 0x10, 0x01, 0x74, 0xc3, 0xd7, 0x6b, 0x10, 0xc2, 0xc1, 0x5d, 0xa0,
            0x57, 0x11, 0xd8, 0xc7, 0xd9, 0xdf, 0x78, 0xc5, 0xc3, 0x09, 0x84, 0x4d,
            0x28, 0x6c, 0xea, 0x55, 0x87, 0x35, 0x44, 0x85, 0xde, 0x70, 0xa8, 0xec,
            0x60, 0x3b, 0x7c, 0x05, 0x12, 0xb5, 0xb3, 0xbd, 0x75, 0x04, 0x40, 0x2b,
            0x6a, 0x35, 0x04, 0x21, 0x73, 0x05, 0x94, 0x08, 0x08, 0x2c, 0xe9, 0xb4,
            0x8c, 0x0d, 0x7c, 0x76, 0xc5, 0x85, 0xa7, 0x0a, 0xa1, 0x91, 0xe0, 0xad,
            0xae, 0xfa, 0x0b, 0xc5, 0xc4, 0x88, 0x7e, 0xbe,
            ]
        self.e = 65537
        self.n = int.from_bytes(bytes(self.mod), "little")
        self.pub = rsa.RSAPublicNumbers(self.e, self.n).public_key()

        self.pem = self.pub.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        # RSA-encrypt the session keys before they are attached to the graph
        self.enc_aes_key = self._rsa_encrypt(self.key)
        self.enc_hmac_key = self._rsa_encrypt(self.hmac_key)
 
    def _ctr_encrypt(self, data_numpy: np.ndarray, iv) -> bytes:
        """AES-CTR encryption of a tensor, without padding: CTR also encrypts a final partial block
        (using only the first bytes of the keystream). If the size is not a multiple of 16 bytes,
        information about the tensor is printed."""
        raw_bytes = data_numpy.tobytes()
        n = len(raw_bytes)

        cipher = Cipher(algorithms.AES(self.key), modes.CTR(iv), backend=self.backend)
        encryptor = cipher.encryptor()
        encrypted_data = encryptor.update(raw_bytes) + encryptor.finalize()

        if n % 16 != 0:
            short = lambda b: b.hex() if len(b) <= 64 else b[:32].hex() + " ... " + b[-32:].hex()
            print("[CTR] ---- tensore non multiplo di 16 byte ----")
            print(f"[CTR] dtype={data_numpy.dtype}, shape={data_numpy.shape}, elementi={data_numpy.size}")
            print(f"[CTR] size = {n} byte = {n // 16} blocchi interi + {n % 16} byte (servirebbero {(-n) % 16} di padding)")
            print(f"[CTR] iv  = {bytes(iv).hex()}")
            print(f"[CTR] key = {self.key[:2].hex()}...{self.key[-2:].hex()}")
            print("[CTR] vettore originale:", np.array2string(data_numpy.reshape(-1), threshold=64, edgeitems=8))
            print("[CTR] originale (hex):  ", short(raw_bytes))
            print("[CTR] cifrato (hex):    ", short(encrypted_data))

        return encrypted_data

    def _ctr_bytes(self, raw: bytes, iv) -> bytes:
        """AES-CTR on raw bytes: encryption and decryption are the same operation."""
        cipher = Cipher(algorithms.AES(self.key), modes.CTR(iv), backend=self.backend)
        encryptor = cipher.encryptor()
        return encryptor.update(raw) + encryptor.finalize()

    def broadcast_encrypted(self, encrypted: np.ndarray, iv, new_shape) -> np.ndarray:
        """Broadcast an already-encrypted constant to `new_shape`: decrypt, broadcast the plaintext and
        re-encrypt the whole array with the same IV as a single CTR stream. Returns an array with the
        same dtype as `encrypted` and shape `new_shape`."""
        dtype = encrypted.dtype
        plain = np.frombuffer(self._ctr_bytes(encrypted.tobytes(), iv), dtype=dtype).reshape(encrypted.shape)
        expanded = np.ascontiguousarray(np.broadcast_to(plain, new_shape))
        new_cipher = self._ctr_bytes(expanded.tobytes(), iv)
        return np.frombuffer(new_cipher, dtype=dtype).reshape(new_shape).copy()

    def _compute_hmac(self, iv: bytes, encrypted: np.ndarray) -> bytes:
        """HMAC-SHA256 over IV || encrypted tensor: binds the IV to the ciphertext, so an IV that is
        tampered with or swapped with another tensor's IV makes verification fail."""
        mac = hmac.new(self.hmac_key, bytes(iv), hashlib.sha256)
        mac.update(np.ascontiguousarray(encrypted).tobytes())
        return mac.digest()

    def _encrypt_weights(self, data_numpy: np.ndarray, iv) -> np.ndarray:
        return np.frombuffer(self._ctr_encrypt(data_numpy, iv), dtype=np.uint8)

    def _encrypt_biases(self, data_numpy: np.ndarray, iv) -> np.ndarray:
        return np.frombuffer(self._ctr_encrypt(data_numpy, iv), dtype=np.uint32)

    def _rsa_encrypt(self, plaintext: bytes) -> bytes:
            ct_be = self.pub.encrypt(
                plaintext,
                padding.OAEP(
                    mgf=padding.MGF1(algorithm=hashes.SHA256()),
                    algorithm=hashes.SHA256(),
                    label=None,
                ),
            )
            return ct_be[::-1]

    # def _rsa_encrypt(self, plaintext: bytes) -> bytes:
    #     m = int.from_bytes(plaintext, "little")
    #     c = pow(m, self.e, self.n)
    #     return c.to_bytes(128, "little")
 
    def process_graph(self, graph: gs.Graph) -> gs.Graph:
        """
        Takes a gs.Graph, encrypts the weights and attaches the weight HMACs to the nodes as attributes.
        """
 
        print(f"hmac_key = {self.hmac_key}")
        print(f"Key = {self.key}")
 
        # Attach both keys to the graph as Python attributes
 
        print("Adding keys...")
 
        # Plaintext keys (testing only): to use them, uncomment these two lines
        # and comment out the RSA-encrypted assignments below.
        # graph.hmac_key = self.hmac_key_hex
        # graph.aes_key = self.key_hex

        graph.hmac_key = self.enc_hmac_key.hex()
        graph.aes_key = self.enc_aes_key.hex()
 
        for node in graph.nodes:
            if len(node.inputs) > 1:
                for input in node.inputs:
                    if isinstance(input, gs.Constant):
                       
                        # Weights
                        if "weight_tensor" in input.name:
                            shape = input.values.shape
                            weights_tensor = np.array(input.values,dtype = np.int8)
                            # weights_tensor = weights_tensor.transpose(0,2,3,1)
 
                            # for i, byte in enumerate(weights_tensor.flatten()):
                            #     print(str(byte),end="\t")
                           
                            #     if (i + 1) % 8 == 0:
                            #         print(",")  
                            #     else:
                            #         print(", ",end="")
                            iv = secrets.token_bytes(16)
                            print(iv.hex())
                            encrypted_bytes = self._encrypt_weights(weights_tensor,iv)
                            encrypted_bytes = encrypted_bytes.reshape(weights_tensor.shape)
                            digest = self._compute_hmac(iv, encrypted_bytes)
                            hmac_array = np.frombuffer(digest,dtype=np.uint32)
                            # input.values = np.array(encrypted_bytes.transpose(0,3,1,2),dtype = np.int8)
                            input.values = np.array(encrypted_bytes,dtype = np.int8)
                            input.values = input.values.reshape(shape)
                            if('hmac' not in node.attrs):
                                node.attrs['hmac'] = True
                            node.attrs[f"{input.name}_hmac"] = (gs.Constant(
                                name = f"{input.name}_hmac",
                                values = hmac_array
                            ))
                            node.attrs[f"{input.name}_iv"] = (gs.Constant(
                                name = f"{input.name}_iv",
                                values = np.frombuffer(iv,dtype=np.uint8)
                            ))
 
                        # MatMul constants
                        elif "MatMul" in input.name or (hasattr(input, 'name') and "fc" in input.name):
                            shape = input.values.shape
                            weights_tensor = np.array(input.values, dtype=np.int8)
                            iv = secrets.token_bytes(16)
                            print(iv.hex())
                            encrypted_bytes = self._encrypt_weights(weights_tensor,iv)
                            encrypted_bytes.shape = weights_tensor.shape
                            digest = self._compute_hmac(iv, encrypted_bytes)
                            hmac_array = np.frombuffer(digest,dtype=np.uint32)
                            input.values = np.array(encrypted_bytes,dtype = np.int32)
                            input.values = input.values.reshape(shape)
                            if('hmac' not in node.attrs):
                                node.attrs['hmac'] = True
                            node.attrs[f"{input.name}_hmac"] = (gs.Constant(
                                name = f"{input.name}_hmac",
                                values = hmac_array
                            ))
                            node.attrs[f"{input.name}_iv"] = (gs.Constant(
                                name = f"{input.name}_iv",
                                values = np.frombuffer(iv,dtype=np.uint8)
                            ))
                           
                            input.values = np.array(encrypted_bytes, dtype=np.int8)
 
                        # Biases
                        elif "mul_tensor" in input.name or "add_tensor" in input.name or "bias_tensor" in input.name:
                            shape = input.values.shape
                            weights_tensor = np.array(input.values,dtype = np.int32)
                            iv = secrets.token_bytes(16);
                            print(iv.hex())
                            encrypted_bytes = self._encrypt_biases(weights_tensor,iv)
                            encrypted_bytes = encrypted_bytes.reshape(weights_tensor.shape)
                            digest = self._compute_hmac(iv, encrypted_bytes)
                            hmac_array = np.frombuffer(digest,dtype=np.uint32)
                            # input.values = np.array(encrypted_bytes.transpose(0,3,1,2),dtype = np.int8)
                            input.values = np.array(encrypted_bytes,dtype = np.int32)
                            input.values = input.values.reshape(shape)
                            if('hmac' not in node.attrs):
                                node.attrs['hmac'] = True
                            node.attrs[f"{input.name}_hmac"] = (gs.Constant(
                                name = f"{input.name}_hmac",
                                values = hmac_array
                            ))
                            node.attrs[f"{input.name}_iv"] = (gs.Constant(
                                name = f"{input.name}_iv",
                                values = np.frombuffer(iv,dtype=np.uint8)
                            ))
 
 
        return graph.cleanup().toposort()