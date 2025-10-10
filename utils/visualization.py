import matplotlib.pyplot as plt
import chess
from PIL import Image
import io
import cairosvg


class TrainingVisualizer:
    """Класс для визуализации процесса обучения и шахматных позиций"""
    
    @staticmethod
    def plot_training_history(history, title="Обучение модели"):
        """Визуализация процесса обучения"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # График точности
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title(f'{title} - Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # График потерь
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title(f'{title} - Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def save_board_image(fen, filename="chess_position.png"):
        """Сохраняет шахматную позицию в файл"""
        board = chess.Board(fen)
        
        # Создаем SVG и конвертируем в PNG
        svg_data = chess.svg.board(board, size=400)
        
        try:
            cairosvg.svg2png(bytestring=svg_data.encode('utf-8'), write_to=filename)
            print(f"Позиция сохранена в {filename}")
        except ImportError:
            print("Установите cairosvg: pip install cairosvg")
            # Альтернатива - сохраняем как SVG
            with open("chess_position.svg", "w") as f:
                f.write(svg_data)
            print("Позиция сохранена как chess_position.svg")
