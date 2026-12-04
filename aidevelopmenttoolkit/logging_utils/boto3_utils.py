from typing import Optional, Tuple, overload

import io
import os

import boto3
from boto3.s3.transfer import TransferConfig
from tqdm import tqdm

from aidevelopmenttoolkit.logging_utils.logger import get_formatted_logger

_CHUNK_SIZE = 1024 * 1024 # 1 MB


logger = get_formatted_logger(name=__name__, level="ERROR")

def create_s3_client():
    """
    Create a boto3 S3 client from environment variables.

    Reads the following environment variables:

    - `DATASET_S3_ENDPOINT_URL` - custom endpoint URL.
    - `DATASET_S3_AWS_ACCESS_KEY_ID` - access key ID.
    - `DATASET_S3_AWS_SECRET_ACCESS_KEY` - secret access key.

    Returns
    -------
    botocore.client.S3
        Configured S3 client.

    Examples
    --------
    >>> import os
    >>> os.environ["DATASET_S3_ENDPOINT_URL"] = "http://localhost:9000"
    >>> os.environ["DATASET_S3_AWS_ACCESS_KEY_ID"] = "minioadmin"
    >>> os.environ["DATASET_S3_AWS_SECRET_ACCESS_KEY"] = "minioadmin"
    >>> client = create_s3_client()
    """

    required = ("DATASET_S3_ENDPOINT_URL", "DATASET_S3_AWS_ACCESS_KEY_ID", "DATASET_S3_AWS_SECRET_ACCESS_KEY")
    missing = [var for var in required if not os.environ.get(var)]

    if missing:
        logger.error(f"Missing required environment variables: {missing}", EnvironmentError)

    return boto3.client(
        "s3",
        endpoint_url=os.environ["DATASET_S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["DATASET_S3_AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["DATASET_S3_AWS_SECRET_ACCESS_KEY"],
    )


@overload
def read_s3_object(
        client,
        bucket: str,
        key: str,
        process_rank: int = 0,
        destination_folder: None = None,
    ) -> bytes:
    ...


@overload
def read_s3_object(
        client,
        bucket: str,
        key: str,
        process_rank: int = 0,
        destination_folder: Optional[str] = None,
    ) -> Optional[bytes]:
    ...


def read_s3_object(
        client,
        bucket: str,
        key: str,
        process_rank: int = 0,
        destination_folder: Optional[str] = None,
    ) -> Optional[bytes]:
    """
    Download an S3 object to memory or to a local destination folder.

    Displays a `tqdm` progress bar during the download, using the
    object's `Content-Length` as the total when available.

    Parameters
    ----------
    client : botocore.client.S3
        S3 client returned by :func:`create_s3_client`.

    bucket : str
        Name of the S3 bucket.

    key : str
        Key (path) of the object inside the bucket.

    process_rank : int, default=0
        Rank of the current process (for distributed setups). 
        This it used to determine the tqdm position, so that multiple processes 
        can display progress bars without overlapping.

    destination_folder : Optional[str], default=None
        If `None`, return the object's content as bytes. Otherwise, download
        directly to this local folder, creating it if needed. The file is
        named after the key's basename and an existing file is overwritten.

    Returns
    -------
    bytes or None
        Raw content of the S3 object when `destination_folder` is `None`.
        Otherwise, `None` after downloading the file.

    Examples
    --------
    >>> client = create_s3_client()
    >>> data = read_s3_object(client, bucket="my-bucket", key="data/file.npy")
    >>> read_s3_object(
    ...     client,
    ...     bucket="my-bucket",
    ...     key="data/file.npy",
    ...     process_rank=0,
    ...     destination_folder="./downloads",
    ... )
    """

    response = client.head_object(Bucket=bucket, Key=key)
    total = response["ContentLength"]

    config = TransferConfig(
        multipart_threshold=_CHUNK_SIZE,
        multipart_chunksize=_CHUNK_SIZE,
    )

    with tqdm(
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=f"Reading {os.path.basename(key)} from S3",
        colour="yellow",
        leave=False,
        position=process_rank,
    ) as progress:
        if destination_folder is not None:
            os.makedirs(destination_folder, exist_ok=True)
            destination_path = os.path.join(destination_folder, os.path.basename(key))
            client.download_file(
                bucket,
                key,
                destination_path,
                Config=config,
                Callback=lambda n: progress.update(n),
            )
            return None

        buffer = io.BytesIO()
        client.download_fileobj(
            bucket,
            key,
            buffer,
            Config=config,
            Callback=lambda n: progress.update(n),
        )

    buffer.seek(0)
    return buffer.getvalue()


def write_s3_object(
        client,
        bucket: str,
        key: str,
        data: bytes,
    ) -> None:
    """
    Upload bytes to an S3 object.

    Displays a `tqdm` progress bar during the upload.

    Parameters
    ----------
    client : botocore.client.S3
        S3 client returned by :func:`create_s3_client`.

    bucket : str
        Name of the destination S3 bucket.

    key : str
        Key (path) of the object to write inside the bucket.

    data : bytes
        Raw bytes to upload.

    Examples
    --------
    >>> client = create_s3_client()
    >>> write_s3_object(client, bucket="my-bucket", key="data/file.npy", data=b"...")
    """

    total = len(data)
    buffer = io.BytesIO(data)

    with tqdm(
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=f"Writing {os.path.basename(key)} to S3",
        colour="green",
        leave=False,
    ) as progress:
        
        try:
            client.upload_fileobj(buffer, bucket, key, Callback=lambda n: progress.update(n))
        except Exception as e:
            logger.error(f"The S3 upload of {key} in the bucket {bucket} as failed. \n{e}")


def parse_s3_path(path: str) -> Tuple[str, str]:
    """Parse an S3 path into bucket and key.

    Parameters
    ----------
    path : str
        S3 path in the format `s3://bucket/key`.

    Returns
    -------
    Tuple[str, str]
        Bucket name and object key.
    """

    s3_path = path.removeprefix("s3://")

    if "/" not in s3_path:
        logger.error("Invalid S3 path. Expected format: 's3://bucket/key'.", ValueError)

    bucket, key = s3_path.split("/", maxsplit=1)

    if not bucket or not key:
        logger.error("Invalid S3 path. Expected format: 's3://bucket/key'.", ValueError)

    return bucket, key
