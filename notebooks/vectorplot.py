import matplotlib.pyplot as plt

# Define the vector
v = [2,5]

# Plot the vector as an arrow
plt.quiver(0, 0, v[0], v[1], angles="xy", scale_units="xy", scale = 1, color="Red")

# Set the limits for the plot
plt.xlim([-5, 5])
plt.ylim([-5, 5])

# Set the labels for the plot
plt.xlabel('X')
plt.ylabel('Y')

# Show the grid lines
plt.grid()

# Show the plot
plt.show()
