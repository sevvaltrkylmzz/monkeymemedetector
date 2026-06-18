"""
meme_matcher.py — Match detected labels to meme images.

How it works:
  1. Load the meme_map.json config file on startup.
  2. Given a detection label (e.g. "thumbs_up"), look up the list of images.
  3. Return a randomly chosen image path from the list.

To add new memes:
  - Put the image in the /memes folder.
  - Add its filename to the relevant category in config/meme_map.json.
"""

import json
import random
import os
from typing import Optional, List

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "config", "meme_map.json"
)

class MemeMatcher:
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config_path = os.path.abspath(config_path)
        self.meme_map = {}
        self._load_config()

    def _load_config(self):
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config not found: {self.config_path}")
        with open(self.config_path, "r") as f:
            self.meme_map = json.load(f)

    def get_meme(self, label: str) -> Optional[str]:
        candidates = self.meme_map.get(label) or self.meme_map.get("neutral", [])
        if not candidates:
            return None
        
        chosen = random.choice(candidates)
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        full_path = os.path.join(project_root, chosen)
        
        if not os.path.exists(full_path):
            return None
        return full_path

    def get_all_labels(self) -> List[str]:
        return list(self.meme_map.keys())

    def reload(self):
        self._load_config()
