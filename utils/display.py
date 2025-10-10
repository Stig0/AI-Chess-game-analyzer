import chess


class PredictionDisplay:
    """Класс для красивого отображения предсказаний"""
    
    @staticmethod
    def display_legal_predictions(fen, predictions):
        """Красиво отображает предсказания легальных ходов"""
        board = chess.Board(fen)
        
        print("=" * 60)
        print("🎯 ПРЕДСКАЗАНИЯ ЛЕГАЛЬНЫХ ХОДОВ")
        print("=" * 60)
        print(f"FEN: {fen}")
        print(f"Ход: {'Белые' if board.turn else 'Черные'}")
        print(f"Всего легальных ходов: {board.legal_moves.count()}")
        print("\nТОП ПРЕДСКАЗАННЫХ ХОДОВ:")
        print("-" * 40)
        
        for i, (move_uci, prob) in enumerate(predictions, 1):
            move_str = PredictionDisplay.format_move(board, move_uci)
            print(f"{i:2d}. {move_str:<15} {prob:.4f} ({prob*100:6.2f}%)")
        
        # Показываем все легальные ходы для сравнения
        PredictionDisplay.display_all_legal_moves(board)
    
    @staticmethod
    def format_move(board, move_uci):
        """Форматирует ход в красивый вид"""
        try:
            move = chess.Move.from_uci(move_uci)
            from_sq = chess.square_name(move.from_square)
            to_sq = chess.square_name(move.to_square)
            move_str = f"{from_sq}→{to_sq}"
            
            # Помечаем специальные ходы
            if board.is_capture(move):
                move_str += " ⚔️"
            if board.is_kingside_castling(move):
                move_str += " ♔"
            if board.is_queenside_castling(move):
                move_str += " ♕"
            if move.promotion:
                move_str += f"→{chess.piece_name(move.promotion).title()}"
                
        except Exception:
            move_str = move_uci
            
        return move_str
    
    @staticmethod
    def display_all_legal_moves(board):
        """Показывает все легальные ходы"""
        print(f"\n📋 Все легальные ходы ({board.legal_moves.count()}):")
        legal_display = []
        for move in board.legal_moves:
            legal_display.append(move.uci())
            if len(legal_display) >= 10:  # Ограничиваем вывод
                break
        
        print(", ".join(legal_display) + 
              ("..." if board.legal_moves.count() > 10 else ""))