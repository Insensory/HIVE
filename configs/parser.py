import yaml

class DotDict(dict):
    """ Dictionary that allows dot notation access. """
    def __getattr__(self, key):
        try:
            value = self[key]
            return DotDict(value) if isinstance(value, dict) else value
        except KeyError:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

def load_yaml_as_dotdict(yaml_path: str) -> DotDict:
    """
    Load a YAML file and convert it to a DotDict object for dot notation access.

    Args:
        yaml_path (str): Path to the YAML file.

    Returns:
        DotDict: Parsed YAML content as a DotDict object.
    """
    try:
        with open(yaml_path, "r", encoding="utf-8") as file:
            yaml_dict = yaml.safe_load(file)
        return DotDict(yaml_dict)
    except Exception as e:
        print(f"Error loading YAML file: {e}")
        return DotDict({})

if __name__ == "__main__":
    config = load_yaml_as_dotdict("configs/resnet50_ip102.yaml")
    
    # Example of accessing values with dot notation
    print(config)
    print(config.model.name)  # Equivalent to config["model"]["name"]
    print(config.training.learning_rate)  # Equivalent to config["training"]["learning_rate"]
