# CS 5720 Neural Network and Deep Learning: Home Assignment 5

**University of Central Missouri, Department of Computer Science & Cybersecurity, Fall 2026**

- **Student name:** Jeffrey Agnitsch
- **Student ID:** 7005146960
- **Instructor:** Dr. I Hua Tsai

This repository contains my short-answer responses for Home Assignment 5. The assignment covers pretrained Transformer models, transfer learning, self-supervised and generative models, few-shot and zero-shot learning, and responsible Artificial Intelligence (AI).

---

## I. Short Answer

### 1. GPT (Generative Pre-Trained Transformer)

**(a) What is the primary purpose of the GPT model, and how does it generate text?**

The primary purpose of the Generative Pre-trained Transformer (GPT) is to generate natural language text by predicting the next token given all of the tokens that came before it. GPT is a decoder-only Transformer that uses masked (causal) self-attention, so each position can attend only to earlier positions. It generates text autoregressively: the prompt is split into tokens, the model outputs a probability distribution over the vocabulary for the next token, one token is chosen (the most likely one, or one sampled from the distribution), that token is appended to the input, and the process repeats until an end token or a length limit is reached.

**(b) Explain how pretraining and fine-tuning are used in GPT.**

Pretraining is self-supervised. The model is trained on a very large corpus of unlabeled text to predict the next token, which teaches it general grammar, word meaning, and language patterns without any human labels. Fine-tuning then continues training those pretrained weights on a much smaller labeled dataset for a specific task, such as sentiment classification or question answering, usually with a small task-specific output layer. Because the model starts from general language knowledge instead of random weights, it needs far less labeled data and training time to perform well on the new task.

### 2. BERT (Bidirectional Encoder Representations from Transformers)

**(a) What is the primary purpose of the BERT model, and how is it different from GPT?**

The primary purpose of Bidirectional Encoder Representations from Transformers (BERT) is language understanding. It produces a contextual embedding for every token, and those embeddings are then used for tasks such as text classification, question answering, and named entity recognition. BERT differs from GPT in three ways. First, BERT uses only the Transformer encoder, while GPT uses only the decoder. Second, BERT is bidirectional, meaning each token attends to the words on both its left and its right, while GPT is unidirectional and sees only the tokens to the left. Third, BERT is built to understand and represent text, while GPT is built to generate text one token at a time.

**(b) Describe two tasks used during BERT pretraining and explain their purposes.**

The first task is Masked Language Modeling (MLM). About 15 percent of the input tokens are selected at random, most of them are replaced with a special [MASK] token, and the model must predict the original tokens using the context on both sides. Its purpose is to force the model to learn deep bidirectional representations of words in context.

The second task is Next Sentence Prediction (NSP). The model is given two sentences, A and B, and must predict whether B actually follows A in the original text or is a random sentence from the corpus (each case occurs half of the time). Its purpose is to teach the model relationships between sentences, which helps on tasks such as question answering and natural language inference.

### 3. Vision Transformer (ViT)

**(a) What is the Vision Transformer (ViT), and how is it used for image classification?**

The Vision Transformer (ViT) is a model that applies the standard Transformer encoder to images instead of using convolutions. The image is split into fixed-size patches (for example 16 by 16 pixels), each patch is flattened and passed through a linear projection to become a patch embedding, and position embeddings are added so the model knows where each patch came from. A learnable classification token is added to the front of the sequence, and the whole sequence is processed by the Transformer encoder using self-attention, so every patch can attend to every other patch. The final output for the classification token is passed to a small classification head that produces the class probabilities.

**(b) Explain how a pretrained ViT model can be adapted to a new image classification task.**

A ViT that was pretrained on a large dataset such as ImageNet is adapted through transfer learning. The original classification head is removed and replaced with a new head that has one output per class in the new task. The new images are resized and preprocessed to match the patch size and input format the model expects. The model is then trained on the new dataset in one of two ways: the pretrained encoder is frozen and only the new head is trained (feature extraction), or some or all of the encoder layers are also updated with a low learning rate (fine-tuning) so the pretrained features adjust to the new data without being destroyed.

### 4. Transfer Learning Fundamentals

**(a) Define transfer learning and explain why it is useful when labeled training data is limited.**

Transfer learning is the practice of taking knowledge a model learned on one task or domain (the source) and reusing it to improve learning on a different but related task or domain (the target). It is useful when labeled data is limited because a deep network trained from scratch on a small dataset tends to overfit and learn poor features. A pretrained model has already learned general features, such as edges and textures in images or grammar and word meaning in text, from a very large dataset. The target task only needs to adapt those features, so it reaches good accuracy with far fewer labeled examples, less training time, and less computing cost.

**(b) Identify two key challenges of transfer learning and briefly explain them.**

The first challenge is domain mismatch, which can cause negative transfer. If the source data and target data are very different (for example everyday photographs versus medical scans), the pretrained features may be irrelevant or misleading, and the transferred model can perform worse than a model trained without transfer.

The second challenge is overfitting and forgetting during fine-tuning. The target dataset is usually small, so updating a large pretrained model on it can cause the model to memorize the small dataset. Training too aggressively, such as with a high learning rate, can also overwrite the useful pretrained knowledge, which is called catastrophic forgetting. Choosing which layers to freeze and using a low learning rate helps control both problems.

### 5. Self-Supervised Learning and Autoencoders

**(a) What is self-supervised learning, and how does it differ from supervised learning?**

Self-supervised learning is a training approach in which the model learns from unlabeled data by creating its own training signal from the data itself. Part of the input is hidden or altered, and the model is trained to predict or reconstruct it. Examples include predicting a masked word, predicting the next token, or reconstructing an input image. It differs from supervised learning in where the labels come from. Supervised learning requires labels provided by humans for every example, which is expensive and limits the amount of data. Self-supervised learning generates the labels automatically from the structure of the data, so it can use very large unlabeled datasets, and the representations it learns can then be transferred to supervised tasks.

**(b) Describe the roles of the encoder and decoder in an autoencoder.**

The encoder takes the input and compresses it into a lower-dimensional representation called the latent code or bottleneck. Its role is to keep the most important features of the input and discard redundancy and noise. The decoder takes that latent code and reconstructs the original input from it. Its role is to map the compressed representation back to the input space. The two parts are trained together to minimize the reconstruction error between the input and the output, which forces the latent code to capture the essential structure of the data.

### 6. Generative Adversarial Networks (GANs)

**(a) What are the two main components of a GAN, and what does each component do?**

A Generative Adversarial Network (GAN) has two neural networks. The generator takes a random noise vector as input and transforms it into a synthetic sample, such as a fake image, with the goal of making it look like it came from the real training data. The discriminator is a binary classifier that receives both real samples from the training set and fake samples from the generator, and outputs the probability that a given sample is real.

**(b) Explain how adversarial training helps the generator produce more realistic images.**

The two networks are trained against each other in a minimax game. The discriminator is trained to correctly separate real images from fake images, while the generator is trained to produce images that the discriminator classifies as real. The generator never sees the real images directly. It learns from the gradients that flow back through the discriminator, which tell it how to change its output to look more real. As the discriminator gets better at spotting fakes, the generator is forced to produce more realistic images to keep fooling it. Ideally, training reaches a balance in which the generated images are so realistic that the discriminator can do no better than guessing, with an output near 0.5.

### 7. Few-Shot and Zero-Shot Learning

**(a) What is the difference between few-shot learning and zero-shot learning?**

In few-shot learning, the model learns to recognize new classes from only a small number of labeled examples per class, such as one to five examples, which are provided in a support set. In zero-shot learning, the model must recognize classes for which it has seen no labeled examples at all. Instead of examples, it relies on auxiliary information about the classes, such as text descriptions, class names, or attributes, to connect what it already knows to the unseen classes. The difference is that few-shot learning uses a few labeled examples of the new classes, and zero-shot learning uses none.

**(b) Explain how CLIP uses image and text representations to perform zero-shot image classification.**

Contrastive Language-Image Pre-training (CLIP) has an image encoder and a text encoder that map images and text into the same shared embedding space. It is pretrained on a very large set of image and caption pairs using a contrastive objective: the similarity between each image and its matching caption is maximized, and the similarity with non-matching captions is minimized. To classify an image without any task-specific training, each class name is written into a text prompt such as "a photo of a dog," and the text encoder turns each prompt into an embedding. The image encoder turns the image into an embedding, the cosine similarity between the image embedding and each text embedding is computed, and the class whose prompt is most similar is the prediction. New classes can be added just by writing new prompts.

### 8. Bias and Discrimination in AI

**(a) Describe one example of AI discrimination discussed in Chapter 12.**

One example from Chapter 12 is job recruiting at Amazon. The company built an algorithm to screen and rank job applicants, and it learned to systematically downgrade the resumes of women for technical jobs such as software developer. The model was trained on resumes the company had received in the past, and most of those came from men, so it learned that male candidates were preferable and penalized resumes that signaled the applicant was a woman. This is discrimination by gender that came from the training data, not from any rule a programmer wrote.

**(b) Explain how biased training data can lead to unfair predictions.**

A model learns whatever statistical patterns are in its training data, and it has no way to tell a legitimate pattern from a historical prejudice. If the data reflects past discrimination, such as biased hiring or lending decisions, the model learns to reproduce those decisions. If a group is underrepresented in the data, the model sees too few examples to learn that group well, and because training minimizes average error, it favors the majority group and makes more errors on the minority group. Removing a protected attribute such as gender or race does not solve the problem by itself, because other features, such as ZIP code or word choice, act as proxies for it. The result is predictions that are systematically less accurate or less favorable for certain groups.

### 9. Fairness, Accountability, and Transparency (FAT)

**(a) Define fairness, accountability, and transparency in responsible deep learning.**

Fairness means the algorithm treats people fairly. It can be defined mathematically in more than one way. Group fairness means the proportion of a protected group that receives a positive classification matches the proportion in the population as a whole. Individual fairness means similar individuals are treated similarly.

Accountability means there is oversight of algorithmic decision makers, similar to the infrastructure that already oversees human decision makers, such as policymakers and courts. It answers the question of who is responsible for the behavior of the model, which can include the developers who design the algorithm, the providers of the data, and the regulators who set the scope of oversight.

Transparency means clearly communicating the capabilities and limitations of the algorithm, so that the people who use it or are affected by it can understand what it can and cannot do and why it made a decision.

**(b) Describe two approaches to reducing bias or improving fairness in machine learning models.**

The first approach is pre-processing, which works on the data before training. The training data is modified so that it no longer carries the bias, for example by collecting more examples of underrepresented groups or rebalancing the data so the model sees each group fairly.

The second approach is optimization at training time, which works on the algorithm and its features. A regularization term is added to the objective function to penalize unfairness, so the model is optimized for both accuracy and fair treatment. Features that reflect bias, such as gender, race, or age, can also be removed from the input.

A third option is to post-process the predictions, for example with a counterfactual check that changes a single feature, such as gender, and tests whether the prediction changes.

---

## AI Use Disclosure

I used Claude and other AI tools as a tutor while completing this assignment, to study the concepts, check my understanding, and help draft these answers. I reviewed every answer, and each one reflects my own understanding of the material.
