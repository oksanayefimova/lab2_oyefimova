import numpy as np

def eig_finder(A):
    res = np.linalg.eig(A)
    eigen_values = np.real(res[0])
    eigen_vectors = np.real(res[1])
    return eigen_values, eigen_vectors

A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
eigen_values, eigen_vectors = eig_finder(A)

for i in range(eigen_values.shape[0]):
    print("λ = " + str(eigen_values[i]))
    print("v = " + str(eigen_vectors[:, i]))
    print("Av = " + str(A @ eigen_vectors[:, i]))
    print("λv = " + str(eigen_values[i] * eigen_vectors[:, i]))
    if np.allclose(A @ eigen_vectors[:, i], eigen_values[i] * eigen_vectors[:, i]):
        print(True)
    else:
        print(False)
