import os

class SystemPromptLoader:
    """
    Simple loader for system prompts stored as markdown or text files.
    """
    @staticmethod
    def load(name: str, prompts_dir: str = "system_prompts") -> str:
        """
        Loads a system prompt by filename (extension optional if .md).
        
        Args:
            name: The name of the prompt file (e.g. "generate_qa" or "generate_qa.MD").
            prompts_dir: Directory containing the prompt files (default: "system_prompts").
            
        Returns:
            str: The content of the prompt file.
            
        Raises:
            FileNotFoundError: If the file doesn't exist.
        """
        # Handle extension if missing
        if not os.path.splitext(name)[1]:
            # Try .MD first (matching current file naming), then .md, then .txt
            candidates = [f"{name}.MD", f"{name}.md", f"{name}.txt"]
        else:
            candidates = [name]
            
        for filename in candidates:
            file_path = os.path.join(prompts_dir, filename)
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
                    
        raise FileNotFoundError(f"Prompt '{name}' not found in {prompts_dir}. Checked: {candidates}")

