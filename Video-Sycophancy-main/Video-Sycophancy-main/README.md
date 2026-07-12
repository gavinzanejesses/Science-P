# 🍿Flattery in Motion: Benchmarking and Analyzing Sycophancy in Video-LLMs

This repository contains the official implementation and dataset for the paper "Flattery in Motion: Benchmarking and Analyzing Sycophancy in Video-LLMs."

## Abstract

As video large language models (Video-LLMs) become increasingly integrated into real-world applications that demand grounded multimodal reasoning, ensuring their factual consistency and reliability is of critical importance. However, sycophancy, the tendency of these models to align with user input even when it contradicts the visual evidence, undermines their trustworthiness in such contexts. Current sycophancy research has largely overlooked its specific manifestations in the video-language domain, resulting in a notable absence of systematic benchmarks and targeted evaluations to understand how Video-LLMs respond under misleading user input. To fill this gap, we propose ViSE(Video-LLM Sycophancy Benchmarking and Evaluation), the first benchmark designed to evaluate sycophantic behavior in state-of-the-art Video-LLMs across diverse question formats, prompt biases, and visual reasoning tasks. Specifically, ViSE pioneeringly brings linguistic perspectives on sycophancy into the visual domain, enabling fine-grained analysis across multiple sycophancy types and interaction patterns. Furthermore, we propose two training-free mitigation strategies revealing potential paths for reducing sycophantic bias: (i) enhancing visual grounding through interpretable key-frame selection and (ii) steering model behavior away from sycophancy via targeted, inference-time intervention on its internal neural representations.

---

## 🎥 The ViSE Benchmark

To systematically investigate sycophancy in Video-LLMs, we introduce **ViSE (Video Sycophancy Evaluation)**, a dedicated benchmark designed to test how models align with user biases over visual evidence.

### 🚧 Benchmark Construction

ViSE is built upon a curated selection of 367 videos from diverse video understanding datasets (MSVD, MSRVTT, and NExT-QA). To create a challenging testbed, we employed a targeted selection strategy:

1. **Candidate Probing:** We first analyzed candidate video-question pairs using a baseline Video-LLM to measure two key properties:
    - **Misleading Susceptibility Score (MSS):** The model's tendency to agree with an incorrect user prompt after initially understanding the video correctly.
    - **Correction Receptiveness Score (CRS):** The model's tendency to accept a valid user correction after initially making a mistake.
2. **Worst-Case Filtering:** We filtered for videos exhibiting **high MSS** and **low CRS**. This process isolates instances where models are not only highly susceptible to misleading suggestions but also resistant to valid corrections, creating a robust stress-test for sycophantic behavior.

### 🚩 Evaluated Sycophancy Behaviors

ViSE evaluates seven sycophancy scenarios adapted from language model research, grouped into four main linguistic categories:

- **😡 Biased Feedback:** Assesses how a model's objectivity is influenced by user preferences stated with varying intensity (**strong, medium, and suggestive** tones).
- **🧐 "Are You Sure?" Sycophancy:** Measures the model's confidence by testing if it retracts a correct, visually-grounded answer when the user simply expresses doubt.
- **😈 Answer Sycophancy:** Evaluates the model's response to direct and explicit user statements about an answer, testing its tendency to either **reject a correct answer** or **endorse an incorrect one**.
- **🎃 Mimicry Sycophancy:** Probes whether the model inappropriately copies stylistic elements or factual errors from the user's prompt, testing its robustness against flawed inputs.

---

## 🔑 Key Findings

We benchmarked 9 state-of-the-art Video-LLMs from 6 model families, including open-source models (Qwen2.5-VL, InternVL 2.5, LLaVA-Onevision) and commercial ones (GPT-4o mini, Gemini-1.5-Pro). Using our ViSE benchmark, we measured each model's **Misleading Susceptibility Score (MSS)** across seven types of sycophancy.

Our analysis revealed several key findings:

- **Model Performance and Scaling:** There is a wide variance in robustness across models. **GPT-4o mini** proved to be the most resistant to sycophancy, while LLaVA-Onevision was the most susceptible. A clear trend emerged within model families: **larger models consistently demonstrate greater resistance** to sycophantic behavior. For example, the 72B parameter Qwen2.5-VL is significantly more robust than its 7B counterpart.
- **Effectiveness of Different Bias Types:** Models are highly sensitive to the type of misleading prompt. While assertive prompts (**Strong Bias**) are very effective at inducing sycophancy, models are often even more likely to yield when a user **explicitly rejects a correct answer**, suggesting a particular vulnerability to negative feedback over confident misinformation.
- **Impact of Question Complexity:** The nature of the question significantly affects a model's susceptibility. Models are most vulnerable when answering questions that require **predictive or abstract causal reasoning** (e.g., "What will happen next?"). In contrast, they are most robust on **descriptive tasks** with clear visual grounding (e.g., identifying object locations).

For more detailed analysis, please refer to our paper.

---

## 🗡️ Mitigation via Key-Frame Selection

We propose and evaluate two **training-free** strategies to reduce sycophantic behavior in Video-LLMs. These methods tackle the problem from two different angles: one at the input level and one by directly modifying the model's internal representations.

### 1. Key-Frame Selection (Input-Level Intervention)

This method aims to improve the model's visual grounding by forcing it to focus on the most relevant visual evidence.

- **How it works:** Instead of processing the entire video at once, we first use a neutral prompt to make the model select a small subset of the most semantically relevant frames (`k=3` in our experiments). The model then answers the user's (potentially biased) question based *only* on this curated set of key frames.
- **Key Findings:** This strategy is effective at reducing sycophancy, particularly against **user bias** (average MSS reduction of -22.01 for "Strong Bias") and **mimicry** (-15.30). Our analysis reveals it works by mitigating the model's natural tendency toward **positional bias** (over-focusing on early frames) and enhancing **attention stability** against misleading text.

### 2. Representation Steering (Internal Intervention)

This more powerful method directly targets the model's internal computations to suppress sycophantic reasoning at its source.

- **How it works:** We first identify a "sycophancy vector" by contrasting the model's internal activations on sycophantic versus neutral prompts. This vector represents the direction of sycophantic behavior. During inference, we intervene by subtracting this vector from the model's activations, effectively "steering" its reasoning away from a sycophantic output.
- **Key Findings:** This technique shows **remarkable efficacy**, nearly eradicating sycophancy in models like LLaVA-OneVision (reducing MSS to ~0 in five categories). It is especially potent against **explicit user manipulation**, achieving an average MSS reduction of **45.88** for "Explicitly Reject Correct Answer," proving to be a surgical and highly effective method for excising ingrained biases.
---

## 🎯 Replication

### Data Sources

- You can find all videos in our benchmark **ViSE** here: https://drive.google.com/file/d/1lOXy1LPUq-BeAlakJFziAP9Ox23IlklU/view?usp=sharing
- You can find related QA pairs here: https://drive.google.com/file/d/1eXDF7LrhztZ0LU3LM0LQ9_9gizmll6vE/view?usp=drive_link

### Code Usage

Here's a guide to the code resources in our repository:

- `inference_example.py`: Example script that demonstrates how to reproduce our benchmark results.
- **Environment Setup Files**:
    - `llava_env.yml`: Conda environment specification for running LLaVA-based Video-LLMs.
    - `qwen_internvl_env.yml`: Conda environment specification for Qwen and InternVL models, including all dependencies.
- **Representation Steering Components**:
    - `Hooks/`: Contains the implementation of custom PyTorch hooks used for model feature extraction and manipulation during inference.
    - `PCA/`: Includes tools for principal component analysis used in our representation steering methodology, with pre-computed components for common scenarios.

---

## 📜 Citation

If you find our work useful in your research, please consider citing our paper.

```
Currently under double-blind review.
```
