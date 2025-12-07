#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Менеджер промптов для версионирования и управления системными промптами
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

logger = logging.getLogger(__name__)

class PromptManager:
    """Менеджер для работы с системными промптами"""
    
    def __init__(self, prompts_file: str = "prompts/system_prompts.json"):
        """
        Инициализация менеджера промптов
        
        Args:
            prompts_file: Путь к файлу с промптами
        """
        self.prompts_file = Path(prompts_file)
        self.prompts: List[Dict[str, Any]] = []
        self.current_prompt_id: Optional[str] = None
        self.load_prompts()
    
    def load_prompts(self) -> bool:
        """Загрузка промптов из файла"""
        try:
            if self.prompts_file.exists():
                with open(self.prompts_file, 'r', encoding='utf-8') as f:
                    self.prompts = json.load(f)
                
                # Устанавливаем первый промпт как текущий, если не установлен
                if not self.current_prompt_id and self.prompts:
                    self.current_prompt_id = self.prompts[0]["system_prompt_id"]
                
                logger.info(f"Загружено {len(self.prompts)} промптов")
                return True
            else:
                logger.warning(f"Файл промптов {self.prompts_file} не найден")
                return False
        except Exception as e:
            logger.error(f"Ошибка загрузки промптов: {e}")
            return False
    
    def save_prompts(self) -> bool:
        """Сохранение промптов в файл"""
        try:
            self.prompts_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.prompts_file, 'w', encoding='utf-8') as f:
                json.dump(self.prompts, f, ensure_ascii=False, indent=2)
            logger.info(f"Промпты сохранены в {self.prompts_file}")
            return True
        except Exception as e:
            logger.error(f"Ошибка сохранения промптов: {e}")
            return False
    
    def get_prompt(self, prompt_id: Optional[str] = None) -> Optional[str]:
        """
        Получение промпта по ID
        
        Args:
            prompt_id: ID промпта (если None, возвращает текущий)
            
        Returns:
            Текст промпта или None
        """
        target_id = prompt_id or self.current_prompt_id
        if not target_id:
            return None
        
        for prompt in self.prompts:
            if prompt["system_prompt_id"] == target_id:
                return prompt["system_prompt"]
        
        return None
    
    def get_prompt_info(self, prompt_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Получение полной информации о промпте"""
        target_id = prompt_id or self.current_prompt_id
        if not target_id:
            return None
        
        for prompt in self.prompts:
            if prompt["system_prompt_id"] == target_id:
                return prompt
        
        return None
    
    def set_current_prompt(self, prompt_id: str) -> bool:
        """Установка текущего промпта"""
        for prompt in self.prompts:
            if prompt["system_prompt_id"] == prompt_id:
                self.current_prompt_id = prompt_id
                logger.info(f"Установлен промпт: {prompt_id}")
                return True
        
        logger.warning(f"Промпт {prompt_id} не найден")
        return False
    
    def get_all_prompts(self) -> List[Dict[str, Any]]:
        """Получение списка всех промптов"""
        return self.prompts.copy()
    
    def get_prompts_by_version(self, version: str) -> List[Dict[str, Any]]:
        """Получение промптов по версии"""
        return [p for p in self.prompts if p.get("version") == version]
    
    def get_prompts_by_language(self, language: str) -> List[Dict[str, Any]]:
        """Получение промптов по языку"""
        return [p for p in self.prompts if p.get("language") == language]
    
    def add_prompt(self, 
                   prompt_id: str,
                   prompt_text: str,
                   description: str,
                   version: str = "1.0",
                   language: str = "russian") -> bool:
        """Добавление нового промпта"""
        # Проверяем, нет ли уже такого ID
        for existing in self.prompts:
            if existing["system_prompt_id"] == prompt_id:
                logger.warning(f"Промпт с ID {prompt_id} уже существует")
                return False
        
        new_prompt = {
            "system_prompt_id": prompt_id,
            "version": version,
            "language": language,
            "system_prompt": prompt_text,
            "description": description,
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "author": "user"
        }
        
        self.prompts.append(new_prompt)
        logger.info(f"Добавлен новый промпт: {prompt_id}")
        return self.save_prompts()
    
    def update_prompt(self, 
                     prompt_id: str,
                     prompt_text: Optional[str] = None,
                     description: Optional[str] = None) -> bool:
        """Обновление существующего промпта"""
        for prompt in self.prompts:
            if prompt["system_prompt_id"] == prompt_id:
                if prompt_text:
                    prompt["system_prompt"] = prompt_text
                if description:
                    prompt["description"] = description
                prompt["updated_at"] = datetime.now().strftime("%Y-%m-%d")
                logger.info(f"Обновлен промпт: {prompt_id}")
                return self.save_prompts()
        
        logger.warning(f"Промпт {prompt_id} не найден для обновления")
        return False
    
    def delete_prompt(self, prompt_id: str) -> bool:
        """Удаление промпта"""
        for i, prompt in enumerate(self.prompts):
            if prompt["system_prompt_id"] == prompt_id:
                if prompt_id == self.current_prompt_id:
                    # Если удаляем текущий, переключаемся на первый доступный
                    if self.prompts:
                        self.current_prompt_id = self.prompts[0]["system_prompt_id"] if i > 0 else (self.prompts[1]["system_prompt_id"] if len(self.prompts) > 1 else None)
                
                del self.prompts[i]
                logger.info(f"Удален промпт: {prompt_id}")
                return self.save_prompts()
        
        logger.warning(f"Промпт {prompt_id} не найден для удаления")
        return False
    
    def reload_prompts(self) -> bool:
        """Перезагрузка промптов из файла (без сохранения текущего промпта)"""
        old_current = self.current_prompt_id
        result = self.load_prompts()
        # Восстанавливаем текущий промпт, если он все еще существует
        if old_current:
            for prompt in self.prompts:
                if prompt["system_prompt_id"] == old_current:
                    self.current_prompt_id = old_current
                    break
        return result

