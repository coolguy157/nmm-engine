import json
import os
import time
import uuid
from collections import deque
from urllib import error, request

DISCORD_WEBHOOK_URL = os.getenv(
    "DISCORD_WEBHOOK_URL",
    "https://discord.com/api/webhooks/1498561807810564146/vYsut4NnMESiIO_5o036WaNF4fLEjaJx0AeHA99OhtIfAOMY1Pp7Iy_bxStBaZU4OFeR",
)
DISCORD_MAX_FILE_BYTES = 8 * 1024 * 1024 - 4096
DISCORD_MAX_FILES_PER_REQUEST = 10
DISCORD_REQUEST_MIN_INTERVAL = 0.4
DISCORD_REQUEST_TIMEOUT = 60.0
DISCORD_USER_AGENT = "Morris-Variant/1.0 (Language=Python)"


class DiscordExportError(RuntimeError):
    pass


class DiscordWebhookExporter:
    def __init__(self, webhook_url=DISCORD_WEBHOOK_URL):
        self.webhook_url = webhook_url
        self._request_times = deque()

    def _prune_request_times(self):
        now = time.monotonic()
        while self._request_times and now - self._request_times[0] >= 2.0:
            self._request_times.popleft()

    def _wait_for_rate_limit(self):
        self._prune_request_times()
        if len(self._request_times) >= 5:
            sleep_for = 2.0 - (time.monotonic() - self._request_times[0]) + 0.05
            if sleep_for > 0:
                time.sleep(sleep_for)
        else:
            elapsed = time.monotonic() - self._request_times[-1] if self._request_times else None
            if elapsed is not None and elapsed < DISCORD_REQUEST_MIN_INTERVAL:
                time.sleep(DISCORD_REQUEST_MIN_INTERVAL - elapsed)

    def _record_request(self):
        self._request_times.append(time.monotonic())

    def _split_file_bytes(self, file_name, file_bytes):
        if len(file_bytes) <= DISCORD_MAX_FILE_BYTES:
            return [(file_name, file_bytes)]

        base, ext = os.path.splitext(file_name)
        chunks = []
        for index in range(0, len(file_bytes), DISCORD_MAX_FILE_BYTES):
            part_number = len(chunks) + 1
            chunk_name = f"{base}.part{part_number:03d}{ext}"
            chunks.append((chunk_name, file_bytes[index:index + DISCORD_MAX_FILE_BYTES]))
        return chunks

    def _prepare_attachments(self, files):
        attachments = []
        for file_path in files:
            if not file_path or not os.path.exists(file_path):
                continue
            with open(file_path, "rb") as handle:
                file_bytes = handle.read()
            attachments.extend(self._split_file_bytes(os.path.basename(file_path), file_bytes))
        return attachments

    def _chunk_attachments(self, attachments):
        for start in range(0, len(attachments), DISCORD_MAX_FILES_PER_REQUEST):
            yield attachments[start:start + DISCORD_MAX_FILES_PER_REQUEST]

    def _build_multipart(self, payload_json, files):
        boundary = f"----morrisvariant{uuid.uuid4().hex}"
        body = bytearray()

        def add_text(text):
            body.extend(text.encode("utf-8"))

        add_text(f"--{boundary}\r\n")
        add_text('Content-Disposition: form-data; name="payload_json"\r\n\r\n')
        add_text(payload_json)
        add_text("\r\n")

        for index, (file_name, file_bytes) in enumerate(files):
            add_text(f"--{boundary}\r\n")
            add_text(
                f'Content-Disposition: form-data; name="files[{index}]"; filename="{file_name}"\r\n'
            )
            add_text("Content-Type: application/octet-stream\r\n\r\n")
            body.extend(file_bytes)
            add_text("\r\n")

        add_text(f"--{boundary}--\r\n")
        return bytes(body), boundary

    def _post_batch(self, payload_json, files):
        body, boundary = self._build_multipart(payload_json, files)
        req = request.Request(self.webhook_url, data=body, method="POST")
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
        req.add_header("User-Agent", DISCORD_USER_AGENT)
        req.add_header("Accept", "application/json")

        while True:
            self._wait_for_rate_limit()
            try:
                with request.urlopen(req, timeout=DISCORD_REQUEST_TIMEOUT) as response:
                    response.read()
                self._record_request()
                return
            except error.HTTPError as exc:
                if exc.code != 429:
                    raise DiscordExportError(f"Discord export failed: HTTP {exc.code}") from exc

                retry_after = 2.0
                try:
                    payload = json.loads(exc.read().decode("utf-8", "ignore"))
                    retry_after = float(payload.get("retry_after", retry_after))
                except Exception:
                    pass
                time.sleep(retry_after)

    def export_files(self, files, message=None, dry_run=False):
        attachments = self._prepare_attachments(files)
        batches = list(self._chunk_attachments(attachments))

        if dry_run:
            return [[file_name for file_name, _ in batch] for batch in batches]

        if not batches:
            return 0

        sent = 0
        for index, batch in enumerate(batches, start=1):
            content = message or ""
            if len(batches) > 1:
                content = f"{content} ({index}/{len(batches)})" if content else f"({index}/{len(batches)})"
            payload_json = json.dumps({"content": content})
            self._post_batch(payload_json, batch)
            sent += len(batch)
        return sent
