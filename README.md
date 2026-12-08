# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.




## DESIGN STEPS
### STEP 1: 

Import the required libraries, including PyTorch, Torchvision, NumPy and Matplotlib for model development and visualization.

### STEP 2: 
Load the MNIST training and testing datasets and convert the images into tensors using appropriate transformations.


### STEP 3: 

Add random noise to the original images using a noise addition function and clamp the pixel values between 0 and 1.

### STEP 4: 

Design a Convolutional Autoencoder consisting of an encoder and decoder. The encoder compresses the input image, while the decoder reconstructs the image.

### STEP 5: 

Initialize the model, Mean Squared Error (MSE) loss function and Adam optimizer. Train the model using noisy images as input and original clean images as target output.

### STEP 6: 

Evaluate the trained model using test images and visualize the original images, noisy images and denoised images to observe the reconstruction performance.



## PROGRAM

### Name:S.NITHYASRI

### Register Number:212225040289

```python
# Autoencoder Definition
class DenoisingAutoencoder(nn.Module):
    def __init__(self):

      super(DenoisingAutoencoder, self).__init__()

      # Encoder
      self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

      # Decoder
      self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(-x.size(0), 28 * 28) if False else x.view(x.size(0), -1)
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        decoded = decoded.view(-1, 1, 28, 28)
        return decoded

```



# Initialize model
```
model = DenoisingAutoencoder().to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)
```

# Training function
```
def train(model, loader, criterion, optimizer, epochs=5):

 for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, _ in loader:

            images = images.to(device)

            # Add noise
            noisy_images = add_noise(images)

            # Forward pass
            outputs = model(noisy_images)

            # Calculate loss using original images
            loss = criterion(outputs, images)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(loader):.4f}")
```

# Visualization function
```
def visualize_denoising(model, loader, num_images=10):
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)
            outputs = model(noisy_images)
            break

    images = images.cpu().numpy()
    noisy_images = noisy_images.cpu().numpy()
    outputs = outputs.cpu().numpy()

    print("Name:  S.NITHYASRI                 ")
    print("Register Number:  212225040289                ")
    plt.figure(figsize=(18, 6))
    for i in range(num_images):
        # Original
        ax = plt.subplot(3, num_images, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title("Original")
        plt.axis("off")

        # Noisy
        ax = plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(noisy_images[i].squeeze(), cmap='gray')
        ax.set_title("Noisy")
        plt.axis("off")

        # Denoised
        ax = plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        ax.set_title("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
```
### OUTPUT

### Model Summary

Model architecture summary.
Training loss for each epoch.
Original MNIST images.
Noisy images after adding random noise.
Denoised images reconstructed by the autoencoder.

### Training loss
<img width="707" height="572" alt="image" src="https://github.com/user-attachments/assets/26ec524b-1061-4dc1-ac19-b13e7e1ef930" />

## Original vs Noisy Vs Reconstructed Image
<img width="1685" height="612" alt="image" src="https://github.com/user-attachments/assets/59824477-1142-4c17-bcb4-ff616654a031" />


## RESULT
Thus, the Convolutional Autoencoder for image denoising was successfully developed and implemented using PyTorch. The model was trained using the MNIST dataset with noisy images as input and original images as target output. The denoised images were successfully reconstructed and visualized, demonstrating the ability of the autoencoder to reduce noise and recover image details.
