import chess


class ChessUtils:
    """Утилиты для работы с шахматами"""
    
    @staticmethod
    def validate_fen(fen):
        """Проверяет валидность FEN строки"""
        try:
            board = chess.Board(fen)
            return True
        except ValueError:
            return False
    
    @staticmethod
    def get_position_info(fen):
        """Возвращает информацию о позиции"""
        board = chess.Board(fen)
        return {
            'turn': 'Белые' if board.turn else 'Черные',
            'legal_moves': board.legal_moves.count(),
            'is_check': board.is_check(),
            'is_checkmate': board.is_checkmate(),
            'is_stalemate': board.is_stalemate()
        }