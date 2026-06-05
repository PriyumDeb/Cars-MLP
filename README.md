# Cars-MLP
# Neural Engine: Multi-Layer Perceptron (MLP) Language Model

## 🚀 The Evolution: From Bigram to MLP

This repository documents the evolution of my custom-built generative AI architectures.
Previously, I maded a foundational Bigram language model(hyper bigram). While the Bigram model was an excellent entry point into understanding negative log-likelihood and probability distributions, it suffered from a severe limitation: it possessed zero long-term memory it was worse than a gold fish.
Because it only looked at a single previous character to predict the next one, trying to generate complex, structured text—like high-performance car names—resulted in largely unpronounceable gibberish.

To solve this, I architected a **Multi-Layer Perceptron (MLP)** from absolute scratch using PyTorch. By expanding the context window and introducing multi-dimensional character embeddings, this new engine is capable of learning complex phonetic structures, formatting rules, and long-term dependencies. The difference in output quality between the Bigram model and this MLP is night and day.

---

## 📊 The Dataset: High-Octane Automotive Generation

Drawing inspiration from open-world racing and automotive culture, this model was trained on a custom dataset containing over **1,500 highly detailed car brand and model names**. 

Unlike standard, sanitized datasets, this text file required the neural network to dynamically map a wide variety of characters, including uppercase letters, lowercase letters, spaces, hyphens, and numeric model designations. The model dynamically builds its own string-to-integer (`stoi`) and integer-to-string (`itos`) mapping dictionaries at runtime, making the architecture highly adaptable to any future domain transfers.

---

## 🧠 Core Architecture & Mathematical Specifications

Instead of relying on pre-packaged, high-level API wrappers, this network was explicitly programmed to expose the underlying matrix calculus. The architecture strictly adheres to the following hyperparameters:

* **Context Window (Block Size): 5 characters.** The AI looks at the previous 5 characters simultaneously to predict the 6th, giving it a much deeper understanding of syllables and brand name structures compared to the Bigram model.
* **Embedding Space (C): 15 Dimensions.** Each unique character in the dataset is squished into a 10-dimensional vector space. This allows the neural network to mathematically cluster similar characters (e.g., vowels, hyphens, numbers) close together.
* **Hidden Layer:** **165 Neurons**. The core "brain" of the network, utilizing a `tanh` non-linear activation function to process the embedded context.
* **Output Layer:** Raw logits converted into a probability distribution via `Softmax` for autoregressive sampling.

---

## ⚙️ The Training Pipeline & Continuous Evaluation

One of the most critical upgrades in this implementation is the professional-grade training and evaluation pipeline. To prevent the model from blindly memorizing the text file (overfitting), the dataset is strictly partitioned:

1.  **Training Set (80%):** Used exclusively for backpropagation and gradient descent.
2.  **Validation Set (10%):** Used as a midterm checkpoint to verify the model is generalizing its knowledge rather than cheating.
3.  **Test Set (10%):** Locked away completely until the final step of the script to provide a mathematically pure, unbiased loss score.

**Learning Rate Decay Strategy:**
Training is executed in strategic, multi-phase steps:
* **Phase 1 (The Aggressive Climb):** 4000 steps with a high learning rate (`0.21`) to rapidly traverse the loss valley.
* **Phase 2 (The Fine-Tuning):** Further 1000 steps at a heavily reduced learning rate (`0.021`) to carefully descend into the absolute lowest possible loss coordinate without overshooting.

---

## 🏆 Results & Inference

The hyperparameter tuning and learning rate decay were highly successful. The final evaluation on the fully unseen Test Set 

When the model is switched to generation mode (using `torch.multinomial` to sample the probability distributions), the outputs display a fascinating mix of perfect structural understanding and creative hallucination:

**The Hall of Fame (Flawless Structure):**
* `Mercedes-Benz GLA`
* `Mercedes-Benz S-Class`
* `Volkswagen Atria`

**The Generative Hallucinations (AI Creativity):**
* `Chevrolet Tahraeogetsa` (Perfect brand recognition, completely hallucinated model name)
* `Che pkia`

### Conclusion

This project successfully proves that a properly scaled MLP with a robust context window can effectively master the phonetic rules of a specialized domain.
Building this engine from a blank script—including manually routing the forward passes, writing the dataset splits,
and debugging tensor dimension mismatches—serves as the perfect foundational stepping stone before scaling up to deeper, multi-million parameter architectures.
