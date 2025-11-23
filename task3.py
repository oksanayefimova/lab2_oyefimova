import numpy as np

def encrypt_message(message, key_matrix):
    message_vector = np.array([ord(char) for char in message])
    eigen_values, eigen_vectors = np.linalg.eig(key_matrix)
    diagonalized_key_matrix = np.dot(np.dot(eigen_vectors, np.diag(eigen_values)), np.linalg.inv(eigen_vectors))
    encrypted_vector = np.dot(diagonalized_key_matrix, message_vector)
    return encrypted_vector

def decrypt_message(encrypted_vector, key_matrix):
    #eigen_values, eigen_vectors = np.linalg.eig(key_matrix)
    #diagonalized_key_matrix = np.dot(np.dot(eigen_vectors, np.diag(eigen_values)), np.linalg.inv(eigen_vectors))
    #message_vector = np.dot(np.linalg.inv(diagonalized_key_matrix), encrypted_vector)
    message_vector = np.dot(np.linalg.inv(key_matrix), encrypted_vector)
    message_vector = np.round(np.real(message_vector)).astype(int)
    message = np.array([chr(num) for num in message_vector])
    return message

message = 'Hello World!'
print(f"Original message: {message}")
key_matrix = np.random.randint(0, 256, (len(message), len(message)))
vec = encrypt_message(message, key_matrix)
print(f"Encrypted message: {vec}")
decrypted_message = decrypt_message(vec, key_matrix)
print(f"Decrypted message: {''.join(decrypted_message)}")
