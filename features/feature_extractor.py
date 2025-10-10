import chess
import numpy as np


class ChessFeatureExtractor:
    """Класс для извлечения признаков из шахматных позиций"""
    
    def __init__(self):
        self.piece_map = {
            'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
            'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6
        }
    
    def fen_to_matrix(self, fen):
        """Преобразует FEN в числовую матрицу 8x8"""
        board = chess.Board(fen)
        matrix = np.zeros((8, 8), dtype=np.float32)
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                row = 7 - square // 8
                col = square % 8
                matrix[row, col] = self.piece_map[piece.symbol()]
        
        return matrix
    
    def get_additional_features(self, board):
        """Извлекает дополнительные шахматные признаки"""
        features = []
        features.append(1.0 if board.turn else 0.0)
        features.append(1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0)
        features.append(1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0)
        features.append(1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0)
        features.append(1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0)
        features.append(min(board.legal_moves.count() / 50.0, 1.0))
        return np.array(features, dtype=np.float32)
    
    def extract_features(self, fen):
        """Извлекает все признаки из FEN строки"""
        board = chess.Board(fen)
        matrix = self.fen_to_matrix(fen)
        additional_features = self.get_additional_features(board)
        flat_matrix = matrix.flatten()
        all_features = np.concatenate([flat_matrix, additional_features])
        return all_features