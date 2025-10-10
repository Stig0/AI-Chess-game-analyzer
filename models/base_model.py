import chess
import numpy as np
from tensorflow.keras.models import load_model
import joblib
from abc import ABC, abstractmethod


class BaseChessModel(ABC):
    """Абстрактный базовый класс для шахматных моделей"""
    
    def __init__(self, model_path=None):
        self.model = None
        self.label_encoder = None
        self.model_type = 'basic'
        
        if model_path:
            self.load_model(model_path)
    
    @abstractmethod
    def load_model(self, model_path):
        """Загружает модель и вспомогательные данные"""
        pass
    
    @abstractmethod
    def predict(self, fen, top_k=5):
        """Предсказывает топ-K ходов для позиции"""
        pass
    
    def prepare_features(self, fen, feature_extractor):
        """Подготавливает признаки для модели"""
        return feature_extractor.extract_features(fen)