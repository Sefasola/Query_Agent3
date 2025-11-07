import json

### Example Expected Structure
# expected_structure = {
#     "obsecured_text": "str",
#     "redactions": [
#             {
#                 "field": "int",
#                 "replacement": "int",
#                 "findings": [
#                     {
#                         "value": "str",
#                         "start": "int",
#                         "end": "int"
#                     }
#                 ]
#             }
#         ],
#     }
#

TYPE_MAP = {"str": str, "int": int, "float": float, "bool": bool}

def parse_value(key: str, data: str, expected_type: str) -> (str | int):
    """
    Parses a value from the data string based on the expected type.

    Args:
        key (str): The key to parse.
        data (str): The data string to parse from.
        expected_type (type): The expected type of the value.

    Raises:
        ValueError: If the expected type is not supported.

    Returns:
        result (str | int): The parsed value.
    """
    if expected_type not in TYPE_MAP.keys():
        raise ValueError(f"Unsupported type: {expected_type}")
    
    expected_type = TYPE_MAP[expected_type]

    if expected_type == str:
        return data.split('"' + key + '":"')[1].split('",\n"')[0]
    elif expected_type == int:
        return int(data.split('"' + key + '":')[1].split(',\n"')[0])
    else:
        raise ValueError(f"Unsupported type: {expected_type}")

def parse_json(data:str, expected_structure:dict):
    """
    Parses a JSON string and returns a formatted string.

    Args:
        data (str): The JSON string to parse.
        expected_structure (dict): The expected structure of the JSON data.

    Returns:
        result (str): The formatted JSON string.
    """
    try:
        return json.loads(data)
    except json.JSONDecodeError as e:
        data = data.replace(" ", "")
        result = {}
        
        for key, value in expected_structure.items():
            result[key] = parse_value(key, data, value)
            new_data = data.replace(f'"{key}":"{result[key]}",', '')
            
            if new_data == data:
                new_data = data.replace(f'"{key}":{result[key]}', '')
            
            data = new_data

            try:
                rest = json.loads(new_data)
                result.update(rest)
                return result
            except json.JSONDecodeError as e:
                raise e
