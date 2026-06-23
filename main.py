import numpy as np

def convolve2d(image, kernel, padding_type='valid', stride=1):
    """
    Performs a 2D convolution operation with specified padding.

    Args:
        image (np.array): The input 2D image array.
        kernel (np.array): The 2D convolution kernel (filter).
        padding_type (str): 'valid' for no padding, 'same' for padding
                            to ensure output size is same as input size (for stride=1).
        stride (int): The stride for the convolution operation.

    Returns:
        np.array: The convolved output array.
    """
    image_h, image_w = image.shape
    kernel_h, kernel_w = kernel.shape

    pad_top, pad_bottom, pad_left, pad_right = 0, 0, 0, 0
    if padding_type == 'same':
        # For 'same' padding (stride=1), the goal is for output_size = input_size.
        # Output_size = (Input_size + 2*Padding - Kernel_size) / Stride + 1
        # If Output_size = Input_size and Stride = 1:
        # Input_size = Input_size + 2*Padding - Kernel_size + 1
        # 0 = 2*Padding - Kernel_size + 1
        # 2*Padding = Kernel_size - 1
        # Total padding needed is Kernel_size - 1.
        # This padding is distributed as symmetrically as possible.
        total_pad_h = kernel_h - 1
        total_pad_w = kernel_w - 1

        pad_top = total_pad_h // 2
        pad_bottom = total_pad_h - pad_top
        pad_left = total_pad_w // 2
        pad_right = total_pad_w - pad_left

    # Apply padding to the image
    padded_image = np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
    print(f"  Padded image shape: {padded_image.shape}") # Observe how padding changes the input dimensions

    # Calculate output dimensions based on padded image
    output_h = (padded_image.shape[0] - kernel_h) // stride + 1
    output_w = (padded_image.shape[1] - kernel_w) // stride + 1
    output = np.zeros((output_h, output_w))

    # Perform convolution
    for i in range(0, padded_image.shape[0] - kernel_h + 1, stride):
        for j in range(0, padded_image.shape[1] - kernel_w + 1, stride):
            # Extract the region of interest (ROI)
            roi = padded_image[i:i + kernel_h, j:j + kernel_w]
            # Element-wise multiplication and summation
            output[i // stride, j // stride] = np.sum(roi * kernel)

    return output

# --- Example Usage ---

# 1. Define a sample input image (e.g., a 5x5 grayscale image)
input_image = np.array([
    [1, 1, 1, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 1, 1, 1],
    [0, 0, 1, 1, 0],
    [0, 1, 1, 0, 0]
], dtype=np.float32)

# 2. Define a simple 3x3 kernel (filter)
kernel_3x3 = np.array([
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1]
], dtype=np.float32)

print(f"Input image shape: {input_image.shape}")
print(f"Kernel (3x3) shape: {kernel_3x3.shape}\n")

# --- Case 1: 'valid' padding (no padding) ---
print("--- Convolution with 'valid' padding (no padding) ---")
output_valid = convolve2d(input_image, kernel_3x3, padding_type='valid')
print(f"  Output shape ('valid' padding): {output_valid.shape}") # Expected: (5-3+1)x(5-3+1) = 3x3
print("  Output (valid):\n", output_valid)
print("\n'valid' padding means no extra zeros are added. The kernel only operates where it fully overlaps with the input, leading to a smaller output size.\n")

# --- Case 2: 'same' padding (output size same as input, for stride=1) ---
print("--- Convolution with 'same' padding ---")
output_same = convolve2d(input_image, kernel_3x3, padding_type='same')
print(f"  Output shape ('same' padding): {output_same.shape}") # Expected: 5x5 (same as input)
print("  Output (same):\n", output_same)
print("\n'same' padding adds zeros around the input so the output dimensions match the input dimensions (assuming stride=1). This helps preserve spatial information at the borders.\n")

# --- Case 3: 'same' padding with a 2x2 kernel ---
print("--- Convolution with 'same' padding and a 2x2 kernel ---")
kernel_2x2 = np.array([
    [1, 0],
    [0, 1]
], dtype=np.float32)
print(f"Input image shape: {input_image.shape}")
print(f"Kernel (2x2) shape: {kernel_2x2.shape}\n")
output_same_2x2 = convolve2d(input_image, kernel_2x2, padding_type='same')
print(f"  Output shape ('same' padding, 2x2 kernel): {output_same_2x2.shape}")
print("  Output (same, 2x2 kernel):\n", output_same_2x2)
print("\nEven with an even-sized kernel, 'same' padding aims to keep the output dimensions consistent with the input.\n")
