import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread

def eig_finder(A, p):
    # eigen evaluation
    res = np.linalg.eig(A)
    eigen_values = np.real(res[0])
    eigen_vectors = np.real(res[1])

    # sorting the values
    sorted_indices = np.argsort(eigen_values)[::-1]
    sorted_eigenvalues = eigen_values[sorted_indices]

    # cumulative variance evaluation
    var_ratio = sorted_eigenvalues/sum(sorted_eigenvalues)
    cum_var = np.cumsum(var_ratio)
    components = np.argmax(cum_var >= p) + 1

    # choosing top values and vecs
    top_eigenvalues = sorted_eigenvalues[:components]
    top_eigenvectors = eigen_vectors[:, sorted_indices[:components]]

    return top_eigenvalues, top_eigenvectors, cum_var, components


# 1. Display the original color image and a vector that will contain: image dimensions
# in pixels and the number of main color channels used
# Example of finding this vector
image_raw = imread('/Users/ksyusha/Documents/aquitaine-kittens.jpeg')
#print(image_raw.shape)

# 2. Convert the image to black and white and display the image size and number of
# color channels (0.25 points)

image_sum = image_raw.sum(axis = 2)
print(image_sum.shape)
image_bw = image_sum/image_sum.max()
print(image_bw.max())
plt.imshow(image_bw, cmap='gray')
plt.title('Kittens')

# 3. Apply PCA to the image_bw component matrix. Display cumulative variance
# and find the number of components needed to cover 95% of the variance. Use
# library tools (NumPy recommended) (0.75 points)

I_mean = np.mean(image_bw, axis = 0)
I_m = image_bw - I_mean
K_cov = np.cov(I_m, rowvar = False)
eigenvalues, eigenvectors, cum_var, components = eig_finder(K_cov, 0.95)
T = I_m @ eigenvectors

# displaying the image
new_image = T @ eigenvectors.T + I_mean

plt.imshow(new_image, cmap='gray')
plt.title('Reconstructed image')

# ----------------------------------------------------------
# Display a graph of the corresponding process (additional 0.5 points)

func = eig_finder(K_cov, 1)
components_range = np.arange(1, len(func[2])+1)
print(f"It is needed {components} components for covering 95% of cumulative variance")
plt.figure(figsize=(8,5))
plt.plot(components_range, func[2])
plt.axhline(y = 0.95, color = 'red', linestyle = '--')
plt.axvline(components, color = 'black', linestyle = '--')
plt.title('Cumulative variance on components')
plt.xlabel('Components')
plt.ylabel('Cumulative variance')

# ----------------------------------------------------------------

# Reconstruct the image for different numbers of components and display the
# corresponding results. Try taking a larger number of components and display the
# corresponding result. Did you get a sharper image? What if you take fewer
# components? (2 points)

def defining_image(p):
    eigenvalues, eigenvectors, cum_var, components = eig_finder(K_cov, p)
    T = I_m @ eigenvectors
    I_reconstructed_centered = T @ eigenvectors.T
    I_reconstructed = I_reconstructed_centered + I_m
    return I_reconstructed, components

fig, ax = plt.subplots(4,2, figsize = (10,15))
a = 1
for i in range(2):
    for j in range(4):
        ax[j,i].imshow(defining_image(a)[0], cmap='gray')
        ax[j, i].set_title(f'Components: {defining_image(a)[1]}')
        a *= 0.94
plt.show()

