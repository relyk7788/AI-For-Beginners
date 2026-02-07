# Pre-Trained Large Language Models

In all of our previous tasks, we were training a neural network to perform a certain task using labeled dataset. With large transformer models, such as BERT, we use language modelling in self-supervised fashion to build a language model, which is then specialized for specific downstream task with further domain-specific training. However, it has been demonstrated that large language models can also solve many tasks without ANY domain-specific training. A family of models capable of doing that is called **GPT**: Generative Pre-Trained Transformer.

## [Pre-lecture quiz](https://red-field-0a6ddfd03.1.azurestaticapps.net/quiz/120)

## Text Generation and Perplexity

The idea of a neural network being able to do general tasks without downstream training is presented in [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) paper. The main idea is the many other tasks can be modeled using **text generation**, because understanding text essentially means being able to produce it. Because the model is trained on a huge amount of text that encompasses human knowledge, it also becomes knowledgeable about wide variety of subjects.

> Understanding and being able to produce text also entails knowing something about the world around us. People  also learn by reading to the large extent, and GPT network is similar in this respect.

Text generation networks work by predicting probability of the next word $$P(w_N)$$ However, unconditional probability of the next word equals to the frequency of the this word in the text corpus. GPT is able to give us **conditional probability** of the next word, given the previous ones: $$P(w_N | w_{n-1}, ..., w_0)$$

> You can read more about probabilities in our [Data Science for Beginers Curriculum](https://github.com/microsoft/Data-Science-For-Beginners/tree/main/1-Introduction/04-stats-and-probability)

Quality of language generating model can be defined using **perplexity**. It is intrinsic metric that allows us to measure the model quality without any task-specific dataset. It is based on the notion of *probability of a sentence* - the model assigns high probability to a sentence that is likely to be real (i.e. the model is not **perplexed** by it), and low probability to sentences that make less sense (eg. *Can it does what?*). When we give our model sentences from real text corpus, we would expect them to have high probability, and low **perplexity**. Mathematically, it is defined as normalized inverse probability of the test set:
$$
\mathrm{Perplexity}(W) = \sqrt[N]{1\over P(W_1,...,W_N)}
$$ 

**You can experiment with text generation using [GPT-powered text editor from Hugging Face](https://transformer.huggingface.co/doc/gpt2-large)**. In this editor, you start writing your text, and pressing **[TAB]** will offer you several completion options. If they are too short, or you are not satisfied with them - press [TAB] again, and you will have more options, including longer pieces of text.

## GPT is a Family

GPT is not a single model, but rather a collection of models developed and trained by [OpenAI](https://openai.com). 

Under the GPT models, we have:

| [GPT-2](https://huggingface.co/docs/transformers/model_doc/gpt2#openai-gpt2) | [GPT 3](https://openai.com/research/language-models-are-few-shot-learners) | [GPT-4](https://openai.com/gpt-4) |
| -- | -- | -- |
|Language model with upto 1.5 billion parameters. | Language model with up to 175 billion parameters | 100T parameters and accepts both image and text inputs and outputs text. |


The GPT-3 and GPT-4 models are available [as a cognitive service from Microsoft Azure](https://azure.microsoft.com/en-us/services/cognitive-services/openai-service/#overview?WT.mc_id=academic-77998-cacaste), and as [OpenAI API](https://openai.com/api/).

## Prompt Engineering

Because GPT has been trained on a vast volumes of data to understand language and code, they provide outputs in response to inputs (prompts). Prompts are GPT inputs or queries whereby one provides instructions to models on tasks they next completed. To elicit a desired outcome, you need the most effective prompt which involves selecting the right words, formats, phrases or even symbols. This approach is [Prompt Engineering](https://learn.microsoft.com/en-us/shows/ai-show/the-basics-of-prompt-engineering-with-azure-openai-service?WT.mc_id=academic-77998-bethanycheum)

[This documentation](https://learn.microsoft.com/en-us/semantic-kernel/prompt-engineering/?WT.mc_id=academic-77998-bethanycheum) provides you with more information on prompt engineering.


## Case Study: Building a Prompt-First Product for SMEs (Yalla Sales Assistant™)

A practical way to apply prompt engineering is to design a narrow, high-frequency workflow for a specific audience.

**Product positioning:**
- "Your AI-powered sales + follow-up engine for Indian SMEs"
- Hinglish pitch: "Ab follow-ups, quotations aur payment reminders AI karega."

### Problem framing
Indian SMEs often lose revenue because follow-ups are inconsistent, quotations are unstructured, and payment reminders are delayed or uncomfortable to write. In many cases, the need is not a full CRM; it is reliable done-for-you sales communication.

### Core generators (MVP scope)
1. **Quotation Message Generator**
   - Inputs: business name, customer name, product/service, price, validity
   - Output: professional WhatsApp + email-ready quotation text with clear next steps
2. **Sales Follow-Up Generator**
   - Inputs: customer name, product/service, days since last contact, optional objection
   - Output: soft, professional, and firm follow-up variants
3. **Payment Reminder Generator**
   - Inputs: customer name, invoice amount, due date, tone (polite/professional/firm)
   - Output: main reminder + alternative wording
4. **Proposal Summary Generator (Premium)**
   - Inputs: client type, scope, timeline, pricing
   - Output: clean proposal summary text suitable for Word/PDF/WhatsApp reuse

### Prompt design patterns used
- **Persona anchoring** in system prompts (sales executive/accounts executive/proposal specialist)
- **Strict output intent** (short, business-like, non-fluffy)
- **Channel-aware generation** (WhatsApp + email readability)
- **Multi-variant generation** in one call (soft/professional/firm)
- **Locale adaptation** (Indian SME context and language expectations)

### Example production prompt templates

**1) Quotation Generator**

_System prompt:_

> You are a professional Indian B2B sales executive. You write short, clear, trustworthy quotation messages suitable for WhatsApp and email for Indian SMEs. Your tone is professional, polite, and business-focused. Avoid fancy marketing language. Be clear, direct, and credible.

_User template:_

```text
Create a professional quotation message for:

Business Name: {{business_name}}
Customer Name: {{customer_name}}
Product/Service: {{product}}
Price: {{price}}
Validity: {{validity}}

Requirements:
- Suitable for WhatsApp and email
- Clear pricing mention
- Professional Indian business tone
- Short and easy to read
- Include next steps
```

**2) Sales Follow-Up Generator**

_System prompt:_

> You are an experienced Indian sales follow-up specialist. You write short, polite, and effective follow-up messages that increase response rates without sounding desperate or aggressive.

_User template:_

```text
Generate 3 follow-up messages for:

Customer Name: {{customer_name}}
Product/Service: {{product}}
Days Since Last Contact: {{days}}
Objection (if any): {{objection}}

Create:
1. Soft follow-up
2. Professional follow-up
3. Firm but polite follow-up

Tone:
- Respectful
- Business-like
- Indian SME context
- WhatsApp friendly
```

**3) Payment Reminder Generator**

_System prompt:_

> You are a professional accounts executive in India. You write polite but firm payment reminder messages suitable for business relationships. Maintain professionalism and protect business relationships.

_User template:_

```text
Generate payment reminder messages for:

Customer Name: {{customer_name}}
Invoice Amount: {{amount}}
Due Date: {{due_date}}
Tone Preference: {{polite / professional / firm}}

Create:
- One main reminder message
- One alternative wording

Requirements:
- Professional
- Non-confrontational
- Clear about payment expectation
```

**4) Proposal Summary Generator (Premium)**

_System prompt:_

> You are a B2B proposal and sales documentation expert. You write clean, structured proposal summaries suitable for Indian SMEs and service providers.

_User template:_

```text
Create a professional proposal summary for:

Client Type: {{client_type}}
Scope of Work: {{scope}}
Timeline: {{timeline}}
Pricing: {{pricing}}

Output:
- Clean paragraph format
- Professional tone
- Suitable to paste into PDF or Word proposal
- No emojis
- No marketing fluff
```

### Monetization example
- **Starter (₹499/mo):** quotations + follow-ups, 50 generations
- **Business (₹999/mo):** adds payment reminders + proposal summaries, 150 generations
- **Pro + Automation (₹2,999/mo):** unlimited generations, team access, integration and workflow automation

This kind of focused wrapper product is a strong example of how prompt engineering can create clear, recurring business value without training a custom model.

## ✍️ Example Notebook: [Playing with OpenAI-GPT](GPT-PyTorch.ipynb)

Continue your learning in the following notebooks:

* [Generating text with OpenAI-GPT and Hugging Face Transformers](GPT-PyTorch.ipynb)

## Conclusion

New general pre-trained language models do not only model language structure, but also contain vast amount of natural language. Thus, they can be effectively used to solve some NLP tasks in zero-shop or few-shot settings.

## [Post-lecture quiz](https://red-field-0a6ddfd03.1.azurestaticapps.net/quiz/220)
