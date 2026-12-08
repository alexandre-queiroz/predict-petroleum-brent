# Brent Oil Dashboard

Este repositório contém o dashboard de análise do petróleo Brent e um pequeno gerenciador de treinamentos.

## Gerenciador de treinamentos

A primeira tela do gerenciador é **Treinamentos**. Nela é possível cadastrar o nome, a data e o status de cada treinamento, além de pesquisar, filtrar, editar e excluir registros. Os dados ficam salvos localmente em `data/treinamentos.json`.

Para iniciar o gerenciador:

```bash
pip install -r requirements.txt
streamlit run training_app.py
```

O dashboard original do petróleo continua disponível em `main.py`:

```bash
streamlit run main.py
```
