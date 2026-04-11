import io
import logging
from minio import Minio
from minio.error import S3Error

from app.core.config import Settings

logger = logging.getLogger(__name__)


class StorageService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.bucket = settings.MINIO_BUCKET
        self.client = Minio(
            endpoint=settings.MINIO_ENDPOINT,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=settings.MINIO_SECURE,
        )
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            if not self.client.bucket_exists(self.bucket):
                self.client.make_bucket(self.bucket)
                logger.info(f"Created MinIO bucket: '{self.bucket}'")
            else:
                logger.info(f"MinIO bucket '{self.bucket}' already exists.")
        except S3Error as e:
            logger.error(f"MinIO bucket setup failed: {e}")
            raise

    def upload_file(self, file_bytes: bytes, filename: str, content_type: str) -> str:
        """
        Upload bytes to MinIO.
        Returns the object URL path: 'documents/<filename>'.
        """
        try:
            self.client.put_object(
                bucket_name=self.bucket,
                object_name=filename,
                data=io.BytesIO(file_bytes),
                length=len(file_bytes),
                content_type=content_type,
            )
            file_url = f"{self.bucket}/{filename}"
            logger.info(f"Uploaded '{filename}' to MinIO at '{file_url}'")
            return file_url
        except S3Error as e:
            logger.error(f"Failed to upload '{filename}' to MinIO: {e}")
            raise

    def get_file(self, filename: str) -> bytes:
        """Download and return file bytes from MinIO."""
        try:
            response = self.client.get_object(self.bucket, filename)
            data = response.read()
            response.close()
            return data
        except S3Error as e:
            logger.error(f"Failed to download '{filename}' from MinIO: {e}")
            raise
