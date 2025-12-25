# backend_lab3/services/prompt_manager.py
from jinja2 import Environment, FileSystemLoader
import os

class PromptManager:
    def __init__(self):
        # Загружаем шаблоны из папки prompts/
        template_dir = os.path.join(os.path.dirname(__file__), "../prompts")
        self.env = Environment(loader=FileSystemLoader(template_dir))
    
    def get_system_prompt(self, history: str = "") -> str:
        """Генерирует system prompt с историей диалога"""
        template = self.env.get_template("system_prompt.j2")
        return template.render(history=history)
    
    def get_reasoning_prompt(self, user_input: str, history: str = ""):
        """Генерирует промпт для этапа рассуждений с учетом истории диалога"""
        template = self.env.get_template("reasoning_prompt.j2")
        return template.render(user_query=user_input, history=history)

    def get_rag_prompt(self, user_preferences: str, rag_results: list, history: str = "") -> str:
        """
        Генерирует RAG prompt для LLM на основе предпочтений пользователя,
        результатов поиска по эмбеддингам и истории диалога.
        """
        template = self.env.get_template("rag_prompt.j2")
        return template.render(
            user_preferences=user_preferences,
            rag_results=rag_results,
            history=history
        )
