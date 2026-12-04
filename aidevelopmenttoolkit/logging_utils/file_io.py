from typing import Any, Literal, Optional
import io
import os
import json

from botocore.exceptions import ClientError
import h5py
from mlflow.entities import Run

from aidevelopmenttoolkit.logging_utils.logger import get_formatted_logger

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from aidevelopmenttoolkit.logging_utils.boto3_utils import create_s3_client, read_s3_object, write_s3_object, parse_s3_path


_SUPPORTED_EXTENSIONS = {".json", ".yaml", ".yml", ".csv", ".npy", ".npz", ".h5", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

logger = get_formatted_logger(name=__name__, level="ERROR")

def _get_extension(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext not in _SUPPORTED_EXTENSIONS:
        logger.error(
            f"Unsupported file extension '{ext}'. "
            f"Supported: {sorted(_SUPPORTED_EXTENSIONS)}", TypeError
        )
    return ext


def convert_to_serializable_data(data: Any, keep_list: bool = True) -> Any:
    """
    Recursively convert non-serializable objects to standard Python types.

    Handles numpy arrays and scalars, and torch tensors (if available).
    Recurses into dicts, lists, and tuples, preserving the original structure.

    Parameters
    ----------
    data : Any
        Data to convert.

    keep_list : bool, default=True
        Controls how single-element arrays and tensors are converted.

        - If `True` (default), arrays are always converted to lists, so a
          single-element array becomes a one-element list (e.g. `[42]`).
        - If `False`, single-element arrays and tensors are unwrapped to
          their scalar value (e.g. `42`).

    Returns
    -------
    Any
        The same structure with numpy/torch types replaced by standard Python types.

    Examples
    --------
    >>> import numpy as np
    >>> convert_to_serializable_data(np.array([1, 2, 3]))
    [1, 2, 3]

    >>> convert_to_serializable_data(np.array([42]))
    [42]

    >>> convert_to_serializable_data(np.array([42]), keep_list=False)
    42

    >>> convert_to_serializable_data(np.float32(3.14))
    3.14

    >>> convert_to_serializable_data({"a": np.array([1, 2]), "b": np.int64(7)})
    {'a': [1, 2], 'b': 7}

    >>> convert_to_serializable_data({"a": np.array([1, 2]), "b": np.int64(7)}, keep_list=False)
    {'a': [1, 2], 'b': 7}

    >>> convert_to_serializable_data(np.array([[1, 2], [3, 4]]), keep_list=False)
    [[1, 2], [3, 4]]
    """
    try:
        import torch
        if isinstance(data, torch.Tensor):
            result = data.detach().cpu().tolist()
            if not keep_list and data.numel() == 1:
                return result[0] if isinstance(result, list) else result
            return result
    except ImportError:
        pass

    if isinstance(data, np.ndarray):
        if not keep_list and data.size == 1:
            return data.flat[0].item()
        return data.tolist()

    if isinstance(data, np.generic):
        return data.item()

    if isinstance(data, dict):
        return {k: convert_to_serializable_data(v, keep_list=keep_list) for k, v in data.items()}

    if isinstance(data, (list, tuple)):
        converted = [convert_to_serializable_data(item, keep_list=keep_list) for item in data]
        return type(data)(converted)

    return data


def _serialize_data(data: Any, ext: str) -> bytes:
    """
    Serialize data into bytes according to the file extension.

    This function converts supported data formats into raw bytes. The
    resulting bytes can be written directly to a local file or uploaded
    to an S3-compatible object store.

    Parameters
    ----------
    data : Any
        Data to serialize.

        - `.json`: Any JSON-serialisable Python object.
        - `.yaml` / `.yml`: Any object supported by `yaml.safe_dump`.
        - `.csv`: Any object convertible to a `pandas.DataFrame`.
        - `.npy`: Any object supported by `numpy.save`.
        - `.npz` / `.h5`: A dictionary mapping string keys to NumPy arrays.

    ext : str
        File extension that determines the serialization format.

    Returns
    -------
    bytes
        Serialized data as raw bytes.
    """

    if ext in _IMAGE_EXTENSIONS:
        buffer = io.BytesIO()
        if isinstance(data, np.ndarray):
            data = Image.fromarray(data)
        fmt = ext.lstrip(".").upper()
        if fmt == "JPG":
            fmt = "JPEG"
        data.save(buffer, format=fmt)
        return buffer.getvalue()

    if ext in {".npz", ".h5"}:
        if not isinstance(data, dict) or any(
            not isinstance(name, str) or not isinstance(array, np.ndarray)
            for name, array in data.items()
        ):
            logger.error(f"Data for '{ext}' must be a Dict[str, np.ndarray].", TypeError)

        buffer = io.BytesIO()
        if ext == ".npz":
            np.savez_compressed(buffer, **data)
        else:
            with h5py.File(buffer, "w") as archive:
                for name, array in data.items():
                    
                    if not name or any(not part for part in name.split("/")):
                        logger.error("HDF5 dataset names must not be empty.", ValueError)
                    
                    parent_name, _, dataset_name = name.rpartition("/")
                    parent = archive.require_group(parent_name) if parent_name else archive
                    is_scalar = array.ndim == 0
                    dataset = parent.create_dataset(
                        dataset_name,
                        data=np.atleast_1d(array),
                        compression="gzip",
                    )
                    if is_scalar:
                        dataset.attrs["_aidevelopmenttoolkit_scalar"] = True
        return buffer.getvalue()

    data = convert_to_serializable_data(data)

    if ext == ".json":
        return json.dumps(data, indent=4).encode("utf-8")

    elif ext in {".yaml", ".yml"}:
        return yaml.safe_dump(data).encode("utf-8")

    elif ext == ".csv":
        return pd.DataFrame(data).to_csv(index=False).encode("utf-8")

    elif ext == ".npy":
        buffer = io.BytesIO()
        np.save(buffer, data)
        return buffer.getvalue()

    logger.error(f"Unsupported file extension: '{ext}'.", TypeError)


def save_file(
        data: Any, 
        path: str, 
        append: bool = False,
        header: bool = False,
        index: bool = False,
    ) -> None:
    """
    Saves data to a file. The format is deduced from the file extension.

    Supported formats: `.json`, `.yaml` / `.yml`, `.csv`, `.npy`, `.npz`, `.h5`.

    Local paths are written directly to the filesystem. Paths beginning with
    `s3://` are written to an S3-compatible object store using the boto3
    utilities.

    Parameters
    ----------
    data : Any
        Data to be saved.
        - JSON / YAML: any JSON-serialisable object.
        - CSV: any object convertible to a `pandas.DataFrame` or a `pandas.DataFrame` itself.
        - NPY: a `numpy.ndarray`.
        - NPZ / H5: a `dict[str, numpy.ndarray]`, with dictionary keys used as array names.
        - Images (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`, `.webp`): a `PIL.Image.Image` or a `numpy.ndarray`.

    path : str
        Path to the output file, including extension.

        Examples:

        - `"./tmp.json"`
        - `"s3://my-bucket/data/file.json"`

    append : bool, default=False
        If `True`, extends the existing local file instead of overwriting it.

        This parameter is ignored for S3 paths, which are always overwritten.

        - **JSON / YAML list**: extends the list.
        - **JSON / YAML dict**: updates the dict.
        - **CSV**: appends rows (no header written).
        - **NPZ / H5**: adds or overwrites arrays by dictionary key.

    header : bool, default=False
        Only relevant for CSV files. If `True`, writes column names as the first row.
        When appending to an existing CSV file, the header is automatically
        disabled to avoid writing column names in the middle of the file.

    index : bool, default=False
        Only relevant for CSV files. Whether to write row indices.

    Examples
    --------
    >>> save_file({"a": 1}, "./tmp.json")
    >>> save_file([1, 2], "./tmp_list.json")
    >>> save_file({"b": 2}, "./tmp.json", append=True)
    >>> save_file({"x": 1}, "./tmp.yaml")
    >>> save_file([{"col": 1}], "./tmp.csv")
    >>> save_file({"arr": np.array([1, 2, 3])}, "./tmp.npz")
    >>> save_file({"arr": np.array([1, 2, 3])}, "./tmp.h5")

    >>> save_file(
    ...     {"a": 1},
    ...     "s3://my-bucket/data/file.json",
    ... )
    """

    ext = _get_extension(path)

    # Serialize data into bytes for S3 paths
    if path.startswith("s3://"):

        bucket, s3_key = parse_s3_path(path)
        client = create_s3_client()

        serialized_data = _serialize_data(data, ext)

        write_s3_object(
            client=client,
            bucket=bucket,
            key=s3_key,
            data=serialized_data,
        )

        return
    
    # Create parent directory
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    # Handle local JSON files
    if ext == ".json":

        if append and os.path.exists(path):

            with open(path, "r") as f:
                existing = json.load(f)

            if isinstance(existing, list) and isinstance(data, list):
                existing.extend(data)
                data = existing

            elif isinstance(existing, dict) and isinstance(data, dict):
                existing.update(data)
                data = existing
            
            else:
                logger.error(
                    "Cannot append: incompatible JSON types. "
                    f"Respectively: {type(existing)} and {type(data)}.",
                    RuntimeError
                )

        with open(path, "w") as f:
            json.dump(data, f, indent=4)

    # Handle local YAML files
    elif ext in {".yaml", ".yml"}:

        if append and os.path.exists(path):
            with open(path, "r") as f:
                existing = yaml.safe_load(f)

            if isinstance(existing, list) and isinstance(data, list):
                existing.extend(data)
                data = existing

            elif isinstance(existing, dict) and isinstance(data, dict):
                existing.update(data)
                data = existing

            else:
                logger.error("Cannot append: incompatible YAML types.", RuntimeError)

        with open(path, "w") as f:
            yaml.safe_dump(data, f)

    # Handle local CSV files
    elif ext == ".csv":
        df = pd.DataFrame(data)
        if append and os.path.exists(path):
            df.to_csv(path, mode="a", header=False, index=index)
        else:
            df.to_csv(path, index=index, header=header)

    # Handle local NPY files
    elif ext == ".npy":
        np.save(path, data)

    # Handle local compressed array archives
    elif ext in {".npz", ".h5"}:
        if append and os.path.exists(path):
            arrays = load_file(path)
            arrays.update(data)
        else:
            arrays = data

        with open(path, "wb") as f:
            f.write(_serialize_data(arrays, ext))

    # Handle local image files
    elif ext in _IMAGE_EXTENSIONS:
        if isinstance(data, np.ndarray):
            data = Image.fromarray(data)
        data.save(path)


def load_file(
        path: str,
        return_type: Optional[Literal["numpy", "pandas", "pil"]] = "pandas",
        process_rank: int = 0,
        header: Optional[int] = None,
    ) -> Any:
    """
    Loads a file. The format is deduced from the file extension.

    Supported formats: `.json`, `.yaml` / `.yml`, `.csv`, `.npy`, `.npz`, `.h5`.

    Local paths are read directly from the filesystem. Paths beginning with
    `s3://` are read from an S3-compatible object store using the boto3
    utilities.

    Parameters
    ----------
    path : str
        Path to the file, including extension.

        Examples:

        - `"./tmp.json"`
        - `"s3://my-bucket/data/file.json"`

    return_type : Optional[Literal["numpy", "pandas", "pil"]], default="pandas"
        Controls the return type for CSV and image files.

        - CSV: `"pandas"` (default) returns a `pandas.DataFrame`; `"numpy"` returns a `numpy.ndarray`.
        - Images: `"pil"` (default for images) returns a `PIL.Image.Image`; `"numpy"` returns a `numpy.ndarray`.

    process_rank : int, default=0
        Rank of the current process (for distributed setups).
        This it used to determine the tqdm position, so that multiple processes
        can display progress bars without overlapping.

    header : Optional[int], default=None
        Only relevant for CSV files. Row number to use as column names.
        If `None`, the CSV is treated as having no header row.
        When `return_type` is `"numpy"`, the header row is skipped and not
        included in the output. When `return_type` is `"pandas"`, the header
        is passed directly to `pandas.read_csv`. Ignored for non-CSV files.

    Returns
    -------
    Any
        Parsed file content.

    Examples
    --------
    >>> save_file({"a": 1}, "./tmp.json")
    >>> content = load_file("./tmp.json")
    >>> content["a"]
    1

    >>> save_file({"a": 1}, "./tmp.yaml")
    >>> content = load_file("./tmp.yaml")
    >>> content["a"]
    1

    >>> df = load_file("./tmp.csv")
    >>> arr = load_file("./tmp.csv", return_type="numpy")
    >>> content = load_file("s3://my-bucket/data/file.json")
    >>> arrays = load_file("./tmp.npz")
    """

    # Read the file into a common file-like object
    if path.startswith("s3://"):

        bucket, s3_key = parse_s3_path(path)
        client = create_s3_client()

        if file_exists(path) is False:
            logger.error(f"S3 object '{path}' does not exist.", FileNotFoundError)

        file_data = io.BytesIO(
            read_s3_object(
                client=client,
                bucket=bucket,
                key=s3_key,
                process_rank=process_rank,
            )
        )

    else:

        if not os.path.exists(path):
            logger.error(f"File '{path}' does not exist.", FileNotFoundError)


        with open(path, "rb") as f:
            file_data = io.BytesIO(f.read())

    ext = _get_extension(path)

    # Parse the file according to its extension
    if ext == ".json":
        return json.load(file_data)

    elif ext in {".yaml", ".yml"}:
        return yaml.safe_load(file_data)

    elif ext == ".csv":

        df = pd.read_csv(file_data, header=header)

        if return_type == "numpy":
            return df.to_numpy()
        
        elif return_type == "pandas":
            return df

        else:
            logger.error(f"Unsupported return type: '{return_type}'. Supported: 'numpy', 'pandas'.", TypeError)

    elif ext == ".npy":
        return np.load(file_data, allow_pickle=False)

    elif ext == ".npz":
        with np.load(file_data, allow_pickle=False) as npz:
            return {name: npz[name] for name in npz.files}

    elif ext == ".h5":
        arrays = {}
        with h5py.File(file_data, "r") as archive:
            def collect_dataset(name, dataset):
                if isinstance(dataset, h5py.Dataset):
                    array = dataset[()]
                    if dataset.attrs.get("_aidevelopmenttoolkit_scalar", False):
                        array = array[0]
                    arrays[name] = np.asarray(array)

            archive.visititems(collect_dataset)
        return arrays

    elif ext in _IMAGE_EXTENSIONS:
        img = Image.open(file_data)
        img.load()
        if return_type == "numpy":
            return np.array(img)
        elif return_type == "pil":
            return img
        else:
            logger.error(f"Unsupported return type: '{return_type}'. Supported: 'numpy', 'pil'.", TypeError)


def download_from_s3(
        path: str,
        destination_folder: str,
        process_rank: int = 0,
    ) -> None:
    """
    Download an S3 object or folder tree without parsing file contents.

    Only paths beginning with `s3://` are accepted. Any file format can be
    downloaded. Displays a `tqdm` progress bar during the download.

    Parameters
    ----------
    path : str
        S3 path to a file or folder, in the format `s3://bucket/key`.
        A trailing slash identifies a folder. Without a trailing slash,
        an exact object is downloaded if it exists; otherwise the path is
        treated as a folder prefix.

    destination_folder : str
        Local folder in which to save the downloaded object. The folder is
        created if it does not exist. A single file is named after the key's
        basename. For folders, the contents are downloaded directly into
        this folder, preserving subdirectories without including the S3
        folder's root name. Existing files are overwritten.

    process_rank : int, default=0
        Rank of the current process (for distributed setups). This is used
        to determine the tqdm position, so multiple processes can display
        progress bars without overlapping.

    Examples
    --------
    >>> download_from_s3("s3://my-bucket/data/file.npy", "./downloads")
    >>> download_from_s3(
    ...     "s3://my-bucket/data/archive.zip",
    ...     destination_folder="./downloads",
    ...     process_rank=1,
    ... )
    >>> download_from_s3("s3://my-bucket/data/", "./downloads")
    >>> # data/sub/file.npy is saved as ./downloads/sub/file.npy.
    """

    if not path.startswith("s3://"):
        logger.error("Invalid S3 path. Expected format: 's3://bucket/key'.", ValueError)

    bucket, key = parse_s3_path(path)
    client = create_s3_client()

    if not key.endswith("/"):
        try:
            client.head_object(Bucket=bucket, Key=key)
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
                raise
        else:
            read_s3_object(
                client=client,
                bucket=bucket,
                key=key,
                process_rank=process_rank,
                destination_folder=destination_folder,
            )
            return

    prefix = key if key.endswith("/") else f"{key}/"
    destination_root = os.path.realpath(destination_folder)
    paginator = client.get_paginator("list_objects_v2")
    found = False

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            object_key = obj["Key"]
            relative_path = object_key[len(prefix):]
            is_folder = object_key.endswith("/")
            parts = relative_path[:-1].split("/") if is_folder else relative_path.split("/")

            if object_key == prefix:
                os.makedirs(destination_folder, exist_ok=True)
                found = True
                continue

            if not object_key.startswith(prefix) or any(part in ("", ".", "..") for part in parts):
                logger.error(f"Unsafe S3 object key: '{object_key}'.", ValueError)

            local_path = os.path.join(destination_root, *parts)
            if os.path.commonpath((destination_root, os.path.realpath(local_path))) != destination_root:
                logger.error(f"S3 object '{object_key}' would escape the destination folder.", ValueError)

            if is_folder:
                os.makedirs(local_path, exist_ok=True)
            else:
                read_s3_object(
                    client=client,
                    bucket=bucket,
                    key=object_key,
                    process_rank=process_rank,
                    destination_folder=os.path.dirname(local_path),
                )
            found = True

    if not found:
        logger.error(f"S3 object or folder '{path}' does not exist.", FileNotFoundError)


def file_exists(path: str) -> bool:
    """
    Checks if a file exists. Works for both local and S3 paths.

    Parameters
    ----------
    path : str
        Path to the file, including extension.

        Examples:

        - `"./tmp.json"`
        - `"s3://my-bucket/data/file.json"`

    Returns
    -------
    bool
        `True` if the file exists, `False` otherwise.

    Examples
    --------
    >>> save_file({"a": 1}, "./tmp.json")
    >>> file_exists("./tmp.json")
    True
    >>> file_exists("s3://my-bucket/data/file.json")
    False
    """

    if path.startswith("s3://"):
        bucket, key = parse_s3_path(path)
        client = create_s3_client()
        try:
            client.head_object(Bucket=bucket, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
                return False
    

    else:
        return os.path.exists(path)