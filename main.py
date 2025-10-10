import sys
import os
import argparse

# Добавляем пути для импорта
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.legal_moves_model import LegalMovesModel
from models.model_trainer import ChessModelTrainer
from features.feature_extractor import ChessFeatureExtractor
from utils.display import PredictionDisplay
from utils.chess_utils import ChessUtils


class ChessAIAnalyzer:
    """Основной класс для анализа шахматных позиций"""
    
    def __init__(self, retrain_models=False):
        self.model = None
        self.feature_extractor = ChessFeatureExtractor()
        self.trainer = ChessModelTrainer()
        
        if retrain_models:
            self.train_models()
        else:
            self.load_model()
    
    def train_models(self):
        """Обучает все модели заново"""
        print("🚀 Начинаем обучение моделей...")
        
        if not self.trainer.load_data():
            print("❌ Не удалось загрузить данные для обучения")
            return
        
        # Обучаем разные модели
        print("\n" + "="*50)
        print("ОБУЧЕНИЕ МОДЕЛЕЙ")
        print("="*50)
        
        # Базовая модель
        # self.trainer.train_basic_model()
        
        # CNN модель
        # self.trainer.train_cnn_model()
        
        # Модель с легальными ходами
        self.trainer.train_legal_moves_model()
        
        print("✅ Все модели успешно обучены!")
        
        # Загружаем основную модель для использования
        self.load_model()
    
    def load_model(self):
        """Загружает модель для предсказаний"""
        try:
            self.model = LegalMovesModel()
            print("✅ Модель успешно загружена!")
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            print("💡 Попробуйте запустить с флагом --retrain для обучения моделей")
            self.model = None
    
    def analyze_position(self, fen, top_k=5):
        """Анализирует позицию и возвращает предсказания"""
        if not self.model:
            print("❌ Модель не загружена!")
            return None
        
        if not ChessUtils.validate_fen(fen):
            print("❌ Неверный FEN формат!")
            return None
        
        try:
            predictions = self.model.predict(fen, self.feature_extractor, top_k)
            return predictions
        except Exception as e:
            print(f"❌ Ошибка при анализе позиции: {e}")
            return None
    
    def display_analysis(self, fen, top_k=5):
        """Анализирует и отображает результат"""
        predictions = self.analyze_position(fen, top_k)
        if predictions:
            PredictionDisplay.display_legal_predictions(fen, predictions)
        return predictions
    
    def run_examples(self):
        """Запускает примеры анализа позиций"""
        test_positions = [
            {
                "name": "Стартовая позиция",
                "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
            },
            {
                "name": "Сицилианская защита", 
                "fen": "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2"
            },
            {
                "name": "Сложная миттельшпильная позиция",
                "fen": "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2P1PN2/PP1NBPPP/R1BQ1RK1 w - - 4 8"
            }
        ]
        
        for position in test_positions:
            print(f"\n{'='*60}")
            print(f"Анализ: {position['name']}")
            print(f"{'='*60}")
            
            self.display_analysis(position['fen'], top_k=5)


def main():
    """Основная функция с аргументами командной строки"""
    parser = argparse.ArgumentParser(description='Шахматный AI анализатор')
    parser.add_argument('--retrain', action='store_true', 
                       help='Переобучить модели перед использованием')
    parser.add_argument('--fen', type=str, 
                       help='Анализировать конкретную FEN позицию')
    parser.add_argument('--top-k', type=int, default=5,
                       help='Количество лучших ходов для показа')
    
    args = parser.parse_args()
    
    # Создаем анализатор
    analyzer = ChessAIAnalyzer(retrain_models=args.retrain)
    
    if not analyzer.model:
        print("Не удалось загрузить модель. Завершение работы.")
        return
    
    # Анализ конкретной позиции или примеров
    if args.fen:
        print(f"🔍 Анализ позиции: {args.fen}")
        analyzer.display_analysis(args.fen, args.top_k)
    else:
        print("🎯 Запуск примеров анализа позиций")
        analyzer.run_examples()


if __name__ == "__main__":
    main()
