import chess
import os
import numpy as np
from tensorflow.keras.models import load_model
import joblib
from .base_model import BaseChessModel


class LegalMovesModel(BaseChessModel):
    # ... существующий код ...
    """Модель с учетом легальных ходов"""
    
    def __init__(self, model_path='models/chess_legal_moves_model.h5',
                 move_to_idx_path='models/move_to_idx.pkl',
                 all_moves_path='models/all_possible_moves.pkl'):
        self.move_to_idx = None
        self.all_possible_moves = None
        self.model_type = 'legal_cnn'
        super().__init__(model_path)
    
    def load_model(self, model_path='models/chess_legal_moves_model.h5', 
                   move_to_idx_path='models/move_to_idx.pkl', 
                   all_moves_path='models/all_possible_moves.pkl'):
        """Загружает модель с учетом легальных ходов"""
        try:
            self.model = load_model(model_path)
            self.move_to_idx = joblib.load(move_to_idx_path)
            self.all_possible_moves = joblib.load(all_moves_path)
            
            print("✅ Модель с легальными ходами загружена успешно!")
            print(f"Количество возможных ходов: {len(self.all_possible_moves)}")
            
        except Exception as e:
            print(f"❌ Ошибка при загрузке модели: {e}")
            raise
    
    def predict(self, fen, feature_extractor, top_k=5):
        """
        Предсказывает только легальные ходы для данной позиции
        
        Args:
            fen: шахматная позиция
            feature_extractor: экстрактор признаков
            top_k: количество лучших ходов для возврата
        """
        board = chess.Board(fen)
        
        # Создаем маску легальных ходов
        legal_mask = np.zeros(len(self.all_possible_moves), dtype=np.float32)
        legal_moves_uci = []
        
        for move in board.legal_moves:
            move_uci = move.uci()
            if move_uci in self.move_to_idx:
                idx = self.move_to_idx[move_uci]
                legal_mask[idx] = 1.0
                legal_moves_uci.append(move_uci)
        
        # Подготавливаем входные данные
        board_matrix = feature_extractor.fen_to_matrix(fen).reshape(1, 8, 8, 1)
        additional_features = feature_extractor.get_additional_features(board).reshape(1, -1)
        legal_mask = legal_mask.reshape(1, -1)
        
        # Предсказание
        probabilities = self.model.predict(
            [board_matrix, additional_features, legal_mask], 
            verbose=0
        )[0]
        
        # Собираем результаты только для легальных ходов
        results = []
        for move_uci in legal_moves_uci:
            idx = self.move_to_idx[move_uci]
            prob = probabilities[idx]
            results.append((move_uci, prob))
        
        # Сортируем по вероятности
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_k]
    
    def model_exists(self):
        """Проверяет, существуют ли файлы модели"""
        required_files = [
            'chess_legal_moves_model.h5',
            'move_to_idx.pkl', 
            'all_possible_moves.pkl'
        ]
        return all(os.path.exists(f) for f in required_files)