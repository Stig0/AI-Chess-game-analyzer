# Chess AI Analyzer

AI-powered chess position analyzer with move prediction capabilities.

## Features

- Predict top moves for any chess position
- Support for legal moves only prediction
- Multiple model architectures (Basic, CNN, Legal Moves)
- Beautiful visualization of predictions

Possible output (python main.py):

<img width="782" height="592" alt="output" src="https://github.com/user-attachments/assets/0d29337c-4c1b-4a10-8705-c9ee5480387c" />

## Metrics

 - The model finds only legal moves in a given position
 - Accuracy and loss during model training (50 epochs)

## Possible enhancements
 - Increase training sample size
 - Increase input parameters (e.g., player ELO ratings, time pressure, tournament situation, etc.)
 - Split data into different styles (aggressive/defensive/etc.). Obviously, next moves depend on players, so the model could predict depending on the style of a considered player
 - Theoretically, ChessBase can be added to create different models for each player
 - Chess960 might be a potential direction of development

## Installation

### Using pip
```bash
pip install -r requirements.txt
