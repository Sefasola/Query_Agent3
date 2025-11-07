import yaml
import os

def load_settings():
    config_path = os.path.join("config", "settings.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def get_model_name(agent_name: str):
    settings = load_settings()
    return settings["models"].get(agent_name)
