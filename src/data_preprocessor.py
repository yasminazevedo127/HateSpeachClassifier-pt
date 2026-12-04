import pandas as pd
import re

class HateSpeechPreprocessor:
    """
    Classe responsável exclusivamente pelo processamento e higienização
    de textos para modelos de Processamento de Linguagem Natural como o BERTimbau.
    """
    @staticmethod
    def restore_characters(text):
        if not isinstance(text, str):
            return text
        contains_cjk = bool(re.search(r'[一-鿿]', text))
        if contains_cjk:
            try:
                return text.encode('gbk', errors='ignore').decode('utf-8', errors='ignore')
            except:
                pass
        return text

    @staticmethod
    def clean_newlines_for_bert(text):
        if not isinstance(text, str):
            return text
        text = text.replace('\n', ' ').replace('\r', ' ')
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def preprocess(self, text):
        text = self.restore_characters(text)
        text = self.clean_newlines_for_bert(text)
        return text


class DatasetHateSpeechPT:
    def __init__(self, train_id, test_id, dummy_vote_id, preprocessor=None):
        self.train_id = train_id
        self.test_id = test_id
        self.dummy_vote_id = dummy_vote_id
        self.url_train = f'https://drive.google.com/uc?export=download&id={self.train_id}'
        self.url_test = f'https://drive.google.com/uc?export=download&id={self.test_id}'
        self.url_dummy_vote = f'https://drive.google.com/uc?export=download&id={self.dummy_vote_id}'
        self.train_df = None
        self.test_df = None
        self.dummy_vote_df = None
        self.synthetic_df = None
        self.preprocessor = preprocessor if preprocessor else HateSpeechPreprocessor()

    def load_data(self):
        print("Iniciando o carregamento dos datasets do Google Drive...")
        try:
            self.train_df = pd.read_csv(self.url_train, encoding='utf-8')
            self.test_df = pd.read_csv(self.url_test, encoding='utf-8')
            self.dummy_vote_df = pd.read_csv(self.url_dummy_vote, encoding='utf-8')
            print("Todos os datasets foram carregados com sucesso!")
        except Exception as e:
            print(f"Erro ao carregar dados: {e}")

    def load_synthetic_data(self, file_id):
        print("Baixando dataset sintético do Google Drive...")
        url_synthetic = f"https://drive.google.com/uc?export=download&id={file_id}"
        try:
            self.synthetic_df = pd.read_csv(url_synthetic)
            if self.preprocessor:
                print("Pré-processando coluna 'text' do dataset sintético...")
                self.synthetic_df['text'] = self.synthetic_df['text'].apply(self.preprocessor.preprocess)
            print("Dataset sintético carregado com sucesso!")
            return self.synthetic_df
        except Exception as e:
            print(f"Erro ao carregar dados sintéticos: {e}")
            return None

    def merge_synthetic_data(self):
        if self.train_df is None:
            raise ValueError("O dataset de treino original ainda não foi carregado!")
        if self.synthetic_df is None:
            raise ValueError("O dataset sintético precisa ser carregado antes da fusão!")
        print("Concatenando dados originais de treino com os sintéticos...")
        self.train_df = pd.concat([self.train_df, self.synthetic_df], ignore_index=True)
        print(f"Fusão concluída! Novo tamanho do dataset de treino: {len(self.train_df)} linhas.")

    def clean_texts(self, column='text'):
        if self.train_df is not None:
            print(f"Pré-processando coluna '{column}' (Treino)...")
            self.train_df[column] = self.train_df[column].apply(self.preprocessor.preprocess)
        if self.test_df is not None:
            print(f"Pré-processando coluna '{column}' (Teste)...")
            self.test_df[column] = self.test_df[column].apply(self.preprocessor.preprocess)
        if self.dummy_vote_df is not None:
            print(f"Pré-processando coluna '{column}' (Dummy Vote)...")
            self.dummy_vote_df[column] = self.dummy_vote_df[column].apply(self.preprocessor.preprocess)

    def group_rare_classes(self, threshold=100):
        if self.train_df is None:
            raise ValueError("O dataset de treino original precisa estar carregado.")
        target_cols = ['ageism', 'aporophobia', 'body_shame', 'capacitism', 
                       'lgbtphobia', 'political', 'racism', 'religious_intolerance',
                       'misogyny', 'xenophobia']
        existing_cols = [c for c in target_cols if c in self.train_df.columns]
        print("\n--- Verificando distribuição de amostras por classe no treino original ---")
        rare_classes = []
        for col in existing_cols:
            sum_positives = int(self.train_df[col].sum())
            print(f"Classe '{col}': {sum_positives} amostras reais.")
            if sum_positives < threshold and col != 'other':
                rare_classes.append(col)
        if not rare_classes:
            print("Nenhuma classe com menos de", threshold, "amostras encontrada!")
            return
        print(f"\nClasses raras identificadas (< {threshold} amostras): {rare_classes}")
        print("Agrupando ocorrências dessas classes raras na coluna 'other'...")
        if 'other' not in self.train_df.columns:
            self.train_df['other'] = 0
        for df in [self.train_df, self.test_df, self.dummy_vote_df]:
            if df is not None:
                has_rare_condition = df[rare_classes].sum(axis=1) > 0
                df.loc[has_rare_condition, 'other'] = 1
                df[rare_classes] = 0
        print("Agrupamento concluído com sucesso em todos os conjuntos de dados!")