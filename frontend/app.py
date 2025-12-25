import streamlit as st
import requests
import time
from datetime import datetime

# Конфигурация (берётся из переменных окружения в Docker)
BACKEND_URL = "http://backend:8000"  # Имя сервиса в docker-compose

# Инициализация состояния
if 'results' not in st.session_state:
    st.session_state.results = None
if 'search_time' not in st.session_state:
    st.session_state.search_time = 0.0

# Заголовок и описание
st.set_page_config(page_title="🎮 Game Recommender", layout="wide")
st.title("🎮 Content-Based Game Recommender System")
st.markdown("""
<i>Сравнение эмбеддинг-моделей и методов поиска похожих игр по описанию</i>
""", unsafe_allow_html=True)

# Sidebar для настроек
with st.sidebar:
    st.header("⚙️ Параметры поиска")
    
    # Выбор модели
    model = st.selectbox(
        "Модель эмбеддингов",
        ["nomic-embed-text", "all-minilm"],
        index=0,
        help="nomic-embed-text: точнее, но медленнее. all-minilm: быстрее, но менее точно."
    )
    
    # Выбор типа данных
    data_type = st.radio(
        "Тип данных для эмбеддинга",
        ["Только описание", "Описание + жанры"],
        index=1,
        help="Комбинирование данных часто даёт лучшие результаты"
    )
    
    # Выбор метрики расстояния
    distance_metric = st.selectbox(
        "Функция расстояния",
        ["cosine", "l2", "ip"],
        format_func=lambda x: {
            "cosine": "Косинусное (угловое расстояние)",
            "l2": "Евклидово (прямое расстояние)",
            "ip": "Скалярное произведение"
        }[x],
        help="Косинусное расстояние обычно лучше для текстовых эмбеддингов"
    )
    
    # Дополнительные параметры
    limit = st.slider("Количество рекомендаций", 1, 20, 5)
    st.divider()
    st.caption("📚 Для полного анализа в лабораторной: проведите серию экспериментов с разными комбинациями параметров и сохраните результаты")

# Основной интерфейс - только поиск по описанию
st.header("🔍 Поиск по описанию игры")

description = st.text_area(
    "Введите описание игры для поиска похожих:",
    placeholder="Пример: Открытый мир, магия, RPG с глубоким сюжетом и боевой системой в реальном времени...",
    height=100
)
search_btn = st.button("Найти похожие игры", type="primary")

# Обработка поиска
if search_btn and description.strip():
    st.session_state.results = None
    start_time = time.time()
    
    with st.spinner("Генерация эмбеддинга и поиск похожих игр..."):
        try:
            # Отправляем запрос в бэкенд
            payload = {
                "description": description,
                "model": model,
                "data_type": "summary" if data_type == "Только описание" else "combined",
                "distance_metric": distance_metric,
                "limit": limit
            }
            
            response = requests.post(f"{BACKEND_URL}/recommend/description", json=payload)
            
            if response.status_code == 200:
                st.session_state.results = response.json()
                st.session_state.search_time = time.time() - start_time
            else:
                st.error(f"Ошибка бэкенда: {response.text}")
                
        except Exception as e:
            st.error(f"Ошибка подключения к бэкенду: {str(e)}")

# Отображение результатов
if st.session_state.results:
    st.success(f"✅ Найдено {len(st.session_state.results)} похожих игр за {st.session_state.search_time:.2f} сек")
    st.subheader("Результаты поиска:")
    
    # Статистика для отчёта
    with st.expander("📊 Данные для лабораторного отчёта"):
        st.write({
            "model_used": model,
            "data_type_used": data_type,
            "distance_metric_used": distance_metric,
            "search_time_sec": st.session_state.search_time,
            "results_count": len(st.session_state.results),
            "timestamp": datetime.now().isoformat()
        })
    
    # Карточки с играми
    for i, game in enumerate(st.session_state.results, 1):
        with st.container(border=True):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown(f"### {i}. {game['title']}")
                st.markdown(f"**Сходство:** {game['similarity']:.4f}")
                st.markdown(f"**Жанры:** {', '.join(game['genres']) if game['genres'] else 'N/A'}")
                st.markdown(f"**Рейтинг:** ⭐ {game['rating'] if game['rating'] else 'N/A'}")
                st.markdown(f"**Дата выхода:** {game['release_date'] if game['release_date'] else 'N/A'}")
                
                if game['summary']:
                    with st.expander("📖 Описание"):
                        st.write(game['summary'][:300] + "..." if len(game['summary']) > 300 else game['summary'])
            
            with col2:
                # Прогресс-бар сходства (нормализуем значение)
                normalized_similarity = max(0.0, min(1.0, game['similarity']))
                st.metric("Сходство", f"{normalized_similarity:.2%}")
                st.progress(normalized_similarity)

# Footer
st.divider()
st.caption("🎓 Лабораторная работа по эмбеддингам | Сделано с ❤️ для учебного проекта")