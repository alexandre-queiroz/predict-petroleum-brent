import json
from datetime import date
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st


DATA_DIR = Path(__file__).parent / "data"
DATA_FILE = DATA_DIR / "treinamentos.json"
STATUS_OPTIONS = ["Agendado", "Em andamento", "Concluído", "Cancelado"]
STATUS_COLORS = {
    "Agendado": "#2563eb",
    "Em andamento": "#d97706",
    "Concluído": "#059669",
    "Cancelado": "#dc2626",
}

st.set_page_config(page_title="Treinamentos", page_icon="📚", layout="wide")


def load_trainings():
    """Load locally saved trainings, returning an empty list on first run."""
    if not DATA_FILE.exists():
        return []
    try:
        content = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        return content if isinstance(content, list) else []
    except (OSError, json.JSONDecodeError):
        st.error("Não foi possível ler os treinamentos salvos. Verifique o arquivo data/treinamentos.json.")
        return []


def save_trainings(items):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def format_date(value):
    try:
        return date.fromisoformat(value).strftime("%d/%m/%Y")
    except (TypeError, ValueError):
        return value or "—"


st.markdown(
    """
    <style>
      .block-container { max-width: 1180px; padding-top: 2rem; }
      .hero { padding: 1.6rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg, #102b46, #176b67); color: white; margin-bottom: 1.4rem; }
      .hero h1 { color: white; margin: 0 0 .35rem 0; font-size: 2.2rem; }
      .hero p { color: #d7eeeb; margin: 0; }
      div[data-testid="stMetric"] { background: #f7fafc; border: 1px solid #e6edf2; padding: 1rem; border-radius: 14px; }
      .training-card { border: 1px solid #e6edf2; border-radius: 12px; padding: 1rem 1.1rem; margin: .55rem 0; background: white; }
      .muted { color: #64748b; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>Treinamentos</h1>'
    '<p>Organize os treinamentos, acompanhe as datas e mantenha o status atualizado.</p></div>',
    unsafe_allow_html=True,
)

trainings = load_trainings()

# Summary metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total", len(trainings))
col2.metric("Agendados", sum(item.get("status") == "Agendado" for item in trainings))
col3.metric("Em andamento", sum(item.get("status") == "Em andamento" for item in trainings))
col4.metric("Concluídos", sum(item.get("status") == "Concluído" for item in trainings))

st.divider()

left, right = st.columns([1, 1.45], gap="large")
with left:
    st.subheader("Adicionar treinamento")
    st.caption("Preencha os dados para incluir um novo treinamento na lista.")
    with st.form("add_training", clear_on_submit=True):
        name = st.text_input("Nome do treinamento", placeholder="Ex.: Integração de novos colaboradores")
        training_date = st.date_input("Data", value=date.today(), format="DD/MM/YYYY")
        status = st.selectbox("Status", STATUS_OPTIONS)
        submitted = st.form_submit_button("＋  Adicionar treinamento", type="primary", use_container_width=True)
        if submitted:
            if not name.strip():
                st.error("Informe o nome do treinamento.")
            else:
                trainings.append(
                    {
                        "id": str(uuid4()),
                        "name": name.strip(),
                        "date": training_date.isoformat(),
                        "status": status,
                    }
                )
                save_trainings(trainings)
                st.success("Treinamento adicionado.")
                st.rerun()

    if trainings:
        st.subheader("Editar ou remover")
        training_ids = [item["id"] for item in trainings]
        training_by_id = {item["id"]: item for item in trainings}
        selected_id = st.selectbox(
            "Selecione um treinamento",
            training_ids,
            format_func=lambda item_id: training_by_id[item_id]["name"],
            key="edit_selection",
        )
        selected = training_by_id[selected_id]
        with st.form("edit_training"):
            edited_name = st.text_input("Nome", value=selected["name"])
            try:
                current_date = date.fromisoformat(selected["date"])
            except (TypeError, ValueError):
                current_date = date.today()
            edited_date = st.date_input("Data", value=current_date, format="DD/MM/YYYY")
            current_status = selected.get("status", STATUS_OPTIONS[0])
            edited_status = st.selectbox(
                "Status",
                STATUS_OPTIONS,
                index=STATUS_OPTIONS.index(current_status) if current_status in STATUS_OPTIONS else 0,
            )
            save_edit = st.form_submit_button("Salvar alterações", use_container_width=True)
            if save_edit:
                if not edited_name.strip():
                    st.error("O nome do treinamento não pode ficar vazio.")
                else:
                    selected.update(
                        name=edited_name.strip(),
                        date=edited_date.isoformat(),
                        status=edited_status,
                    )
                    save_trainings(trainings)
                    st.success("Alterações salvas.")
                    st.rerun()
        if st.button("Excluir treinamento selecionado", use_container_width=True):
            save_trainings([item for item in trainings if item["id"] != selected_id])
            st.success("Treinamento excluído.")
            st.rerun()

with right:
    st.subheader("Lista de treinamentos")
    if trainings:
        filter_col, search_col = st.columns([1, 1])
        status_filter = filter_col.selectbox("Filtrar por status", ["Todos"] + STATUS_OPTIONS)
        search = search_col.text_input("Buscar", placeholder="Nome do treinamento")
        visible = trainings
        if status_filter != "Todos":
            visible = [item for item in visible if item.get("status") == status_filter]
        if search.strip():
            visible = [item for item in visible if search.strip().casefold() in item.get("name", "").casefold()]
        visible = sorted(visible, key=lambda item: item.get("date", ""))

        if not visible:
            st.info("Nenhum treinamento corresponde aos filtros.")
        else:
            rows = []
            for item in visible:
                rows.append(
                    {
                        "Treinamento": item.get("name", ""),
                        "Data": format_date(item.get("date", "")),
                        "Status": item.get("status", "—"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption(f"Exibindo {len(visible)} de {len(trainings)} treinamento(s).")
    else:
        st.info("Ainda não há treinamentos cadastrados. Use o formulário para adicionar o primeiro.")

st.markdown('<p class="muted">Os dados são salvos localmente neste aplicativo.</p>', unsafe_allow_html=True)
