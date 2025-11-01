from unsloth import FastLanguageModel
import torch


model_name = "Qwen/Qwen2-0.5B-Instruct"


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=2048,
    dtype=None,  # auto
    load_in_4bit=True,  # réduit la RAM
)

print("✅ Modèle Qwen chargé avec succès !")


from datasets import load_dataset

dataset = load_dataset("json", data_files="/content/french_alpaca_55k_ok1.json")["train"]
print("✅ Dataset chargé depuis ton fichier :", len(dataset), "exemples")


model = FastLanguageModel.get_peft_model(
    model,
    r=8,
    target_modules=["q_proj", "v_proj"],
    lora_alpha=32,
    lora_dropout=0.06,
    bias="none",
)

print("✅ Modèle prêt pour le fine-tuning LoRA.")


# 🔧 Préparation du dataset pour le modèle Qwen
def tokenize_function(example):
    # Fusionne l’instruction + la réponse (format chatbot)
    text = f"Utilisateur : {example['instruction']}\nAssistant : {example['output']}"
    tokenized = tokenizer(text, truncation=True, padding="max_length", max_length=512)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

# Application du tokenizer sur tout le dataset
tokenized_dataset = dataset.map(tokenize_function)

print("✅ Dataset tokenisé avec succès !")


from datasets import Dataset # Import Dataset
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
import torch

# ⚡ Étape 3 : Configuration de l’entraînement
training_args = TrainingArguments(
    output_dir="outputs_qwen_chatbot",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
    remove_unused_columns=False,
)

data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# Convert the tokenized_dataset to a list of dictionaries for creating a Dataset object
train_dataset_list = []
for i in range(len(tokenized_dataset)):
    train_dataset_list.append({
        "input_ids": torch.tensor(tokenized_dataset[i]["input_ids"]),
        "attention_mask": torch.tensor(tokenized_dataset[i]["attention_mask"]),
        "labels": torch.tensor(tokenized_dataset[i]["labels"])
    })

# Create a Dataset object from the list of dictionaries
train_dataset = Dataset.from_list(train_dataset_list)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset, # Use the Dataset object
    data_collator=data_collator,
)

# 🏋️ Étape 4 : Entraînement
trainer.train()
print("✅ Entraînement terminé !")

model.save_pretrained("outputs_qwen_chatbot")
tokenizer.save_pretrained("outputs_qwen_chatbot")
print("✅ Modèle sauvegardé dans 'outputs_qwen_chatbot'.")


from unsloth import FastLanguageModel


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="outputs_qwen_chatbot",  # ou ton dossier d’output
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

FastLanguageModel.for_inference(model)
print("✅ Modèle fine-tuné chargé avec succès.")


prompt = "Bonjour !."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=150)
print(" Réponse :", tokenizer.decode(outputs[0], skip_special_tokens=True))


prompt = "Bonjour !."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=150)
print(" Réponse :", tokenizer.decode(outputs[0], skip_special_tokens=True))


import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Fonction du chatbot adaptée pour ChatInterface
def chat_with_qwen(message, history):
    inputs = tokenizer(message, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=150)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# Utiliser ChatInterface pour une meilleure expérience chatbot
demo = gr.ChatInterface(
    fn=chat_with_qwen,
    title="Chatbot Qwen",
    description="Discute avec ton modèle Qwen. Tape ton message et appuie sur Entrée.",
    theme="soft",
    textbox=gr.Textbox(
        placeholder="Tapez votre message ici...",
        container=True,
        scale=7
    ),
    # height=600  # Hauteur de la zone de chat - Removed height argument
)

demo.launch(
    height=800,  # Hauteur totale
    width=1000   # Largeur totale
)