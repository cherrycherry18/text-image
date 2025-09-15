from django.contrib import messages
from django.shortcuts import render, HttpResponse
from django.core.files.storage import FileSystemStorage
import os, torch, uuid, time
from django.conf import settings
from users.forms import UserRegistrationForm
from .models import UserRegistrationModel
from diffusers import StableDiffusionPipeline
from PIL import Image
# from better_profanity import profanity

def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            print('Data is Valid')
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
            print("Invalid form")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass

        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})


def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})


def test_text_to_image(request):
    if request.method == "POST":
        description = request.POST.get('description')
        print("Description is:", description)

        # profanity.load_censor_words()

        # def sanitize_prompt(user_input):
        #     if profanity.contains_profanity(user_input):
        #         return None  # Inappropriate content found
        #     return user_input

        # description = sanitize_prompt(description)

        # if description is None:
        #     # Redirect back to the same page if input is inappropriate
        #     pass
        # messages.success(request, "Image is not generated due to inappropriate content.")
        # return render(request, "users/test_form.html", {})

        # Load the pre-trained Stable Diffusion model
        model_id = "CompVis/stable-diffusion-v1-4"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Initialize the pipeline
        pipe = StableDiffusionPipeline.from_pretrained(model_id)
        pipe = pipe.to(device)

        # Function to generate image from text
        def generate_image_from_text(prompt, num_inference_steps=10, guidance_scale=7.5):
            # Generate image
            with torch.autocast("cuda"):
                image = pipe(prompt, num_inference_steps=num_inference_steps, guidance_scale=guidance_scale).images[0]
            return image

        prompt = description
        generated_image = generate_image_from_text(prompt)

        # Save or display the generated image
        # unique_filename = f"generated_image_{uuid.uuid4().hex}.png"
        unique_filename = f"generated_image_{int(time.time())}.png"
        path = os.path.join(settings.MEDIA_ROOT, unique_filename)
        generated_image.save(path)
        image_url = os.path.join(settings.MEDIA_URL, unique_filename)
        # generated_image.show()
        return render(request, "users/test_form_result.html", {"path": path, "image_url": image_url, "text": description})
    else:
        return render(request, "users/test_form.html", {})
    



import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam

def train_gan(request):
    if not request:
        print("Training request not received.")
        return
    
    dataset_name = "oxford_flowers102"
    dataset, info = tfds.load(dataset_name, split="train", as_supervised=True, with_info=True)

    # Image parameters
    IMG_SIZE = (64, 64)
    BATCH_SIZE = 32
    latent_dim = 100  

    # Preprocess images
    def preprocess_image(image, label):
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32) / 255.0  # Normalize to [0,1]
        return image

    dataset = dataset.map(lambda img, lbl: preprocess_image(img, lbl)).batch(BATCH_SIZE)

    # ----------- Build GAN Model -----------

    # Generator Model
    def build_generator():
        model = tf.keras.Sequential([
            layers.Dense(8 * 8 * 256, use_bias=False, input_shape=(latent_dim,)),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.Reshape((8, 8, 256)),  
            layers.Conv2DTranspose(128, (5, 5), strides=(2, 2), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.Conv2DTranspose(3, (5, 5), strides=(2, 2), padding="same", activation="tanh")  
        ])
        return model

    # Discriminator Model
    def build_discriminator():
        model = tf.keras.Sequential([
            layers.Conv2D(64, (5, 5), strides=(2, 2), padding="same", input_shape=(64, 64, 3)),
            layers.LeakyReLU(),
            layers.Dropout(0.3),
            layers.Conv2D(128, (5, 5), strides=(2, 2), padding="same"),
            layers.LeakyReLU(),
            layers.Dropout(0.3),
            layers.Flatten(),
            layers.Dense(1, activation="sigmoid")  # Output: probability (0 = fake, 1 = real)
        ])
        return model

    # Instantiate models
    generator = build_generator()
    discriminator = build_discriminator()

    # Define loss function
    cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=False)

    # Optimizers
    gen_optimizer = Adam(1e-4)
    disc_optimizer = Adam(1e-4)

    # ----------- Training Loop -----------

    EPOCHS = 5000

    @tf.function
    def train_step(real_images):
        current_batch_size = tf.shape(real_images)[0]  # Dynamically get batch size

        noise = tf.random.normal([current_batch_size, latent_dim])
        generated_images = generator(noise, training=True)  

        real_labels = tf.ones((current_batch_size, 1))
        fake_labels = tf.zeros((current_batch_size, 1))

        # Train discriminator
        with tf.GradientTape() as disc_tape:
            real_preds = discriminator(real_images, training=True)
            fake_preds = discriminator(generated_images, training=True)
            d_loss_real = cross_entropy(real_labels, real_preds)
            d_loss_fake = cross_entropy(fake_labels, fake_preds)
            d_loss = (d_loss_real + d_loss_fake) / 2  

        gradients_of_discriminator = disc_tape.gradient(d_loss, discriminator.trainable_variables)
        disc_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

        # Train generator
        misleading_labels = tf.ones((current_batch_size, 1))
        with tf.GradientTape() as gen_tape:
            fake_images = generator(noise, training=True)
            fake_preds = discriminator(fake_images, training=True)
            g_loss = cross_entropy(misleading_labels, fake_preds)

        gradients_of_generator = gen_tape.gradient(g_loss, generator.trainable_variables)
        gen_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))

        return d_loss, g_loss

    # Run training
    for epoch in range(EPOCHS):
        for real_images in dataset:
            d_loss, g_loss = train_step(real_images)
        
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}: D Loss: {d_loss:.4f}, G Loss: {g_loss:.4f}")

    print("Training Complete!")
    return render(request,'users/training.html',{"result":"Training Code completed"})