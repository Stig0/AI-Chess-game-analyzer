import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Input, Conv2D, Flatten, concatenate, Multiply, Softmax
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import chess

from features.feature_extractor import ChessFeatureExtractor
from utils.visualization import TrainingVisualizer


class ChessModelTrainer:
    """Класс для обучения различных шахматных моделей"""
    
    def __init__(self, data_path='tables/fens_training_set.csv'):
        self.data_path = data_path
        self.df = None
        self.feature_extractor = ChessFeatureExtractor()
        self.visualizer = TrainingVisualizer()
        
    def load_data(self):
        """Загружает данные для обучения"""
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"✅ Загружено {len(self.df)} позиций из {self.data_path}")
            return True
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            return False
    
    def train_basic_model(self, save_path='models/chess_basic_model.h5'):
        """Обучает базовую полносвязную модель"""
        print("\n=== ОБУЧЕНИЕ БАЗОВОЙ МОДЕЛИ ===")
        
        # Подготовка данных
        X = np.array([self.feature_extractor.extract_features(fen) for fen in self.df['fen']])
        y, label_encoder = self._prepare_moves(self.df)
        
        # Разделение данных
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Создание модели
        input_dim = X.shape[1]
        num_classes = len(label_encoder.classes_)
        
        model = self._create_basic_model(input_dim, num_classes)
        
        # Обучение
        history = model.fit(
            X_train, y_train,
            epochs=50,
            batch_size=128,
            validation_data=(X_test, y_test),
            verbose=1,
            callbacks=self._get_callbacks()
        )
        
        # Визуализация
        # self.visualizer.plot_training_history(history, "Базовая модель")
        
        # Сохранение
        model.save(save_path)
        joblib.dump(label_encoder, 'models/label_encoder_basic.pkl')
        
        print("✅ Базовая модель обучена и сохранена!")
        return model, label_encoder, history
    
    def train_cnn_model(self, save_path='models/chess_cnn_model.h5'):
        """Обучает CNN модель"""
        print("\n=== ОБУЧЕНИЕ CNN МОДЕЛИ ===")
        
        # Подготовка данных для CNN
        X_boards, X_additional, y_cnn, label_encoder = self._prepare_cnn_data(self.df)
        
        # Разделение данных
        (X_boards_train, X_boards_test, 
         X_additional_train, X_additional_test, 
         y_train, y_test) = train_test_split(
            X_boards, X_additional, y_cnn, test_size=0.2, random_state=42
        )
        
        # Создание модели
        num_classes = len(label_encoder.classes_)
        model = self._create_cnn_model(num_classes)
        
        # Обучение
        history = model.fit(
            [X_boards_train, X_additional_train],
            y_train,
            batch_size=128,
            epochs=50,
            validation_data=([X_boards_test, X_additional_test], y_test),
            callbacks=self._get_callbacks(),
            verbose=1
        )
        
        # Визуализация
        # self.visualizer.plot_training_history(history, "CNN модель")
        
        # Сохранение
        model.save(save_path)
        joblib.dump(label_encoder, 'models/label_encoder_cnn.pkl')
        
        print("✅ CNN модель обучена и сохранена!")
        return model, label_encoder, history
    
    def train_legal_moves_model(self, save_path='models/chess_legal_moves_model.h5'):
        """Обучает модель с учетом легальных ходов"""
        print("\n=== ОБУЧЕНИЕ МОДЕЛИ С ЛЕГАЛЬНЫМИ ХОДАМИ ===")
        
        # Подготовка данных
        (X_boards, X_additional, X_legal_masks, 
         y_moves, move_to_idx, all_possible_moves) = self._prepare_data_with_legal_moves(self.df)
        
        # Разделение данных
        (X_boards_train, X_boards_test, 
         X_additional_train, X_additional_test,
         X_masks_train, X_masks_test,
         y_train, y_test) = train_test_split(
            X_boards, X_additional, X_legal_masks, y_moves, 
            test_size=0.2, random_state=42
        )
        
        # Создание модели
        num_possible_moves = len(all_possible_moves)
        model = self._create_legal_moves_model(num_possible_moves)
        
        print(f"Модель создана для {num_possible_moves} возможных ходов")
        
        # Обучение
        history = model.fit(
            [X_boards_train, X_additional_train, X_masks_train],
            y_train,
            batch_size=128,
            epochs=50,
            validation_data=([X_boards_test, X_additional_test, X_masks_test], y_test),
            callbacks=self._get_callbacks(),
            verbose=1
        )
        
        # Визуализация
        # self.visualizer.plot_training_history(history, "Модель с легальными ходами")
        
        # Сохранение
        model.save(save_path)
        joblib.dump(move_to_idx, 'models/move_to_idx.pkl')
        joblib.dump(all_possible_moves, 'models/all_possible_moves.pkl')
        
        print("✅ Модель с легальными ходами обучена и сохранена!")
        return model, move_to_idx, all_possible_moves, history
    
    def _prepare_moves(self, df):
        """Подготавливает целевые переменные - следующие ходы"""
        moves = df['move'].values
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(moves)
        return y_encoded, label_encoder
    
    def _prepare_cnn_data(self, df):
        """Подготавливает данные для CNN модели"""
        print("Подготовка данных для CNN...")
        
        X_boards = []
        X_additional = []
        y_moves = []
        
        for i, fen in enumerate(df['fen']):
            if i % 10000 == 0 and i > 0:
                print(f"Обработано {i} позиций...")
                
            board = chess.Board(fen)
            
            # Доска 8x8
            board_matrix = self.feature_extractor.fen_to_matrix(fen)
            X_boards.append(board_matrix)
            
            # Дополнительные признаки
            additional_features = self.feature_extractor.get_additional_features(board)
            X_additional.append(additional_features)
            
            # Целевой ход
            y_moves.append(df.iloc[i]['move'])
        
        # Преобразуем в numpy arrays
        X_boards = np.array(X_boards)
        X_additional = np.array(X_additional)
        y_moves = np.array(y_moves)
        
        # Добавляем dimension для канала
        X_boards = X_boards.reshape(X_boards.shape[0], 8, 8, 1)
        
        # Кодируем целевые переменные
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_moves)
        
        print(f"Данные подготовлены!")
        print(f"Размер X_boards: {X_boards.shape}")
        print(f"Размер X_additional: {X_additional.shape}")
        print(f"Размер y_encoded: {y_encoded.shape}")
        print(f"Количество классов: {len(label_encoder.classes_)}")
        
        return X_boards, X_additional, y_encoded, label_encoder
    
    def _prepare_data_with_legal_moves(self, df):
        """Подготавливает данные с масками легальных ходов"""
        print("Подготовка данных с легальными ходами...")
        
        # Создаем полный словарь всех возможных ходов
        all_possible_moves = set()
        for fen in df['fen']:
            board = chess.Board(fen)
            for move in board.legal_moves:
                all_possible_moves.add(move.uci())
        
        all_possible_moves = sorted(list(all_possible_moves))
        num_possible_moves = len(all_possible_moves)
        
        print(f"Всего уникальных ходов в датасете: {num_possible_moves}")
        
        # Создаем mapping ходов к индексам
        move_to_idx = {move: idx for idx, move in enumerate(all_possible_moves)}
        
        X_boards = []
        X_additional = []
        X_legal_masks = []
        y_moves = []
        
        for i, (_, row) in enumerate(df.iterrows()):
            if i % 10000 == 0 and i > 0:
                print(f"Обработано {i} позиций...")
                
            fen = row['fen']
            next_move = row['move']
            
            board = chess.Board(fen)
            
            # Доска 8x8
            board_matrix = self.feature_extractor.fen_to_matrix(fen)
            X_boards.append(board_matrix)
            
            # Дополнительные признаки
            additional_features = self.feature_extractor.get_additional_features(board)
            X_additional.append(additional_features)
            
            # Маска легальных ходов
            legal_mask = np.zeros(num_possible_moves, dtype=np.float32)
            for move in board.legal_moves:
                move_uci = move.uci()
                if move_uci in move_to_idx:
                    legal_mask[move_to_idx[move_uci]] = 1.0
            
            X_legal_masks.append(legal_mask)
            
            # Целевой ход (должен быть легальным)
            if next_move in move_to_idx:
                y_moves.append(move_to_idx[next_move])
            else:
                continue
        
        # Преобразуем в numpy arrays
        X_boards = np.array(X_boards)
        X_additional = np.array(X_additional)
        X_legal_masks = np.array(X_legal_masks)
        y_moves = np.array(y_moves)
        
        # Добавляем dimension для канала
        X_boards = X_boards.reshape(X_boards.shape[0], 8, 8, 1)
        
        print(f"Данные подготовлены!")
        print(f"Размер X_boards: {X_boards.shape}")
        print(f"Размер X_additional: {X_additional.shape}")
        print(f"Размер X_legal_masks: {X_legal_masks.shape}")
        print(f"Размер y_moves: {y_moves.shape}")
        
        return X_boards, X_additional, X_legal_masks, y_moves, move_to_idx, all_possible_moves
    
    def _create_basic_model(self, input_dim, num_classes):
        """Создает базовую полносвязную модель"""
        model = Sequential([
            Input(shape=(input_dim,)),
            Dense(512, activation='relu'),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _create_cnn_model(self, num_classes):
        """Создает CNN модель"""
        # Вход для шахматной доски (8x8)
        board_input = Input(shape=(8, 8, 1), name='board_input')
        
        # Сверточные слои для обработки доски
        x = Conv2D(32, (3, 3), activation='relu', padding='same')(board_input)
        x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = Flatten()(x)
        
        # Вход для дополнительных признаков
        additional_input = Input(shape=(6,), name='additional_input')
        
        # Объединяем
        combined = concatenate([x, additional_input])
        
        # Полносвязные слои
        y = Dense(256, activation='relu')(combined)
        y = Dropout(0.3)(y)
        y = Dense(128, activation='relu')(y)
        outputs = Dense(num_classes, activation='softmax')(y)
        
        model = Model(
            inputs=[board_input, additional_input], 
            outputs=outputs
        )
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _create_legal_moves_model(self, num_possible_moves):
        """Создает модель с учетом легальных ходов"""
        # Вход для шахматной доски (8x8)
        board_input = Input(shape=(8, 8, 1), name='board_input')
        
        # Вход для дополнительных признаков
        additional_input = Input(shape=(6,), name='additional_input')
        
        # Вход для маски легальных ходов
        legal_moves_mask = Input(shape=(num_possible_moves,), name='legal_moves_mask')
        
        # Сверточные слои для обработки доски
        x = Conv2D(32, (3, 3), activation='relu', padding='same')(board_input)
        x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = Flatten()(x)
        
        # Объединяем признаки доски и дополнительные признаки
        combined = concatenate([x, additional_input])
        
        # Полносвязные слои
        y = Dense(512, activation='relu')(combined)
        y = Dropout(0.4)(y)
        y = Dense(256, activation='relu')(y)
        y = Dropout(0.3)(y)
        
        # Выходной слой - вероятности для всех возможных ходов
        all_moves_output = Dense(num_possible_moves, activation='linear', name='all_moves')(y)
        
        # Применяем маску легальных ходов
        masked_output = Multiply()([all_moves_output, legal_moves_mask])
        
        # Softmax только по легальным ходам
        final_output = Softmax()(masked_output)
        
        model = Model(
            inputs=[board_input, additional_input, legal_moves_mask], 
            outputs=final_output
        )
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _get_callbacks(self):
        """Возвращает callbacks для обучения"""
        return [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001,
                verbose=1
            )
        ]
