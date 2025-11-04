import yaml
import os

CONFIG_PATH = os.environ.get("PROMPT_CONFIG_PATH", "prompt_templates.yaml")

def load_prompts():
    with open(CONFIG_PATH, 'r') as f:
        return yaml.safe_load(f)

def get_active_prompt(template_name):
    prompts = load_prompts()
    if template_name not in prompts:
        raise ValueError(f"Prompt template '{template_name}' not found.")
    
    prompt = prompts[template_name]
    return prompt.get("PROMPT_HEAD", ""), prompt.get("TOOL_DEF", [])
