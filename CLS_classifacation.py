from dataclasses import dataclass
from transformers import PreTrainedTokenizer
from typing import List, Generator, Tuple
from transformers import DistilBertModel, DistilBertTokenizer
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
import numpy as np
import math
import csv
import torch


MODEL_NAME = 'distilbert-base-uncased'

tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
bert = DistilBertModel.from_pretrained(MODEL_NAME)

@dataclass
class DataLoader:
    path: str
    tokenizer: PreTrainedTokenizer
    batch_size: int = 512
    max_length: int = 128
    padding: str = None

    def __iter__(self) -> Generator[List[List[int]], None, None]:
        """Iterate over batches"""
        for i in range(len(self)):
            yield self.batch_tokenized(i)

    def __len__(self):
        """Number of batches"""
        total_lines = 0
        with open(self.path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)
            total_lines = sum(1 for _ in reader)
        
        return math.ceil(total_lines / self.batch_size)

    def tokenize(self, batch: List[str]) -> List[List[int]]:
        """Tokenize list of texts"""
        if not batch:
            return []
            
        if self.padding == 'batch':
            padding_strategy = 'longest'
        elif self.padding == 'max_length':
            padding_strategy = 'max_length'
        else:
            padding_strategy = False
                
        encoded = self.tokenizer.batch_encode_plus(
            batch,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            padding = padding_strategy,
            return_tensors = None
            )
            
        return encoded['input_ids']

    def batch_loaded(self, i: int) -> Tuple[List[str], List[int]]:
        """Return loaded i-th batch of data (text, label)"""
        start_idx = i * self.batch_size   
        end_idx = start_idx + self.batch_size

        texts = []
        labels = []
        
        with open(self.path, 'r', encoding='utf-8') as f:
            next(f)

            current_idx = 0
            for line in f:
                if current_idx < start_idx:
                    current_idx += 1
                    continue
                if current_idx >= end_idx:
                    break
                line = line.strip()
                if not line:
                    current_idx += 1
                    continue         
                parts = line.split(',', 4)
                if len(parts) ==  5:
                    _,_,_, sentiment, text = parts

                    sentiment = sentiment.strip().lower()
                    text = text.strip()
                
                    if sentiment == 'negative':
                        label = -1  
                    elif sentiment == 'neutral':
                        label = 0
                    elif sentiment == 'positive':
                        label = 1 
                    else:
                        current_idx += 1
                        continue 
                    
                    texts.append(text)
                    labels.append(label)
               
                current_idx += 1
        
        return texts, labels

    def batch_tokenized(self, i: int) -> Tuple[List[List[int]], List[int]]:
        """Return tokenized i-th batch of data"""
        texts, labels = self.batch_loaded(i)
        if not texts:  # Если текстов нет
            return [], []
        tokens = self.tokenize(texts)
        return tokens, labels 

def attention_mask(padded: List[List[int]]) -> List[List[int]]:
    pad_token_id = 0
    masking = []
    for sequence in padded:
        mask = [1 if token_id != pad_token_id else 0 for token_id in sequence]
        masking.append(mask)
    return masking

def review_embedding(tokens: List[List[int]], model) -> List[List[float]]:
    """Return embedding for batch of tokenized texts"""
    #for tokens, labels in dataloader:
    if not tokens:
        return []
    mask = attention_mask(tokens)
        
    # Конвертируем в тензоры PyTorch
    tokens = torch.tensor(tokens)
    mask = torch.tensor(mask)

    with torch.no_grad():
        output = model(tokens, attention_mask = mask)        
        features = output.last_hidden_state[:,0,:].tolist()
    return features

def evaluate(embeddings, labels, cv = 5, random_state=42) -> List[float]:
    if not isinstance(embeddings, np.ndarray):
        embeddings = np.array(embeddings)
        
    if not isinstance(labels, np.ndarray):
        labels = np.array(labels)
        
    kf = KFold(n_splits = cv, shuffle = True, random_state=random_state)
    
    fold_scores_log_loss = []
    fold_scores_accuracy = []
    fold_scores_roc_auc = []
    
    for train_idx, test_idx in kf.split(embeddings):
        X_train, X_test = embeddings[train_idx], embeddings[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
        
        log_reg = LogisticRegression(
            max_iter=1000,
            solver='newton-cg',
            random_state = random_state
        )
        
        log_reg.fit(X_train, y_train)
        
        y_pred_proba = log_reg.predict_proba(X_test)
        y_pred = log_reg.predict(X_test)
        
        score_log = log_loss(y_test, y_pred_proba)
        fold_scores_log_loss.append(score_log)

        accuracy = accuracy_score(y_test, y_pred)
        fold_scores_accuracy.append(accuracy)

        roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')
        fold_scores_roc_auc.append(roc_auc)
        
    return fold_scores_log_loss, fold_scores_accuracy, fold_scores_roc_auc