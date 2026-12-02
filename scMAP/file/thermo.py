import pandas as pd

from .format import SCData


def load_txt(path: str) -> pd.DataFrame:
    raw = pd.read_table(path)
    if "RetentionTime" in raw.columns:
        raw = raw.drop(columns=["RetentionTime"])
    raw = raw.set_index("Scan")
    return raw.sort_index()


def load_thermo(path: str) -> pd.DataFrame:
    """兼容两类 Thermo 读取器接口：
    1. RawFileReader() + .load(path)
    2. RawFileReader(path) + .GetFullScanMassList()
    """
    from .plugin import RawFileReader

    try:
        reader = RawFileReader()
        if hasattr(reader, "load"):
            raw = reader.load(path)
            return raw.sort_index()
    except TypeError:
        pass

    reader = RawFileReader(path)
    try:
        if hasattr(reader, "load"):
            raw = reader.load(path)
        elif hasattr(reader, "GetFullScanMassList"):
            raw = reader.GetFullScanMassList()
        else:
            raise TypeError("Unsupported RawFileReader interface")
    finally:
        if hasattr(reader, "Close"):
            reader.Close()

    return raw.sort_index()


def load_thermo_data(name: str, path: str) -> SCData:
    data = SCData(name)
    suffix = path.lower()
    if suffix.endswith('.raw'):
        data.raw = load_thermo(path)
    elif suffix.endswith('.txt'):
        data.raw = load_txt(path)
    else:
        raise FileNotFoundError('File not supported')
    return data