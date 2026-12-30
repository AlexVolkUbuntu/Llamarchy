
import os

def core_read_file(path: str) -> str:
    """
    Read the entire contents of a file as a UTF-8 string.

    Args:
        path (str): Relative or absolute path to the file.

    Returns:
        str: The file content. If the file does not exist or cannot be read,
             an exception is raised (handled by the caller).
    """
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def core_write_file(path: str, content: str) -> str:
    """
    Write (overwrite) a string to a file. Creates the file if it does not exist.

    Args:
        path (str): Relative or absolute path to the file.
        content (str): Text content to write.

    Returns:
        str: Confirmation message including the file path.
    """
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    return f"Written to {path}"

def core_append_file(path: str, content: str) -> str:
    """
    Append a string to the end of an existing file. Creates the file if missing.

    Args:
        path (str): Relative or absolute path to the file.
        content (str): Text content to append.

    Returns:
        str: Confirmation message including the file path.
    """
    with open(path, 'a', encoding='utf-8') as f:
        f.write(content)
    return f"Appended to {path}"

def core_list_files(directory: str = ".") -> list:
    """
    Return a list of all entries (files and directories) in the given directory.

    Args:
        directory (str): Directory path. Defaults to the current directory ".".

    Returns:
        list: List of entry names as strings.
    """
    return os.listdir(directory)
