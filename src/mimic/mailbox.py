"""Read emails as tasks: a folder of .eml files (what Outlook, Gmail, Thunderbird export).

Each email becomes one item of a workflow, with its attachments saved where the agent can
read them and upload them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr
from pathlib import Path


@dataclass
class Email:
    id: str
    sender: str  # "Bureau Express Billing <billing@...>"
    address: str  # billing@...
    name: str
    subject: str
    date: str
    body: str
    attachments: list[Path] = field(default_factory=list)

    def fields(self) -> dict:
        """What a workflow can use: {email.subject}, {email.address}, {email.attachment}..."""
        return {
            "id": self.id,
            "sender": self.sender,
            "address": self.address,
            "name": self.name,
            "subject": self.subject,
            "date": self.date,
            "body": self.body,
            "attachment": str(self.document()) if self.document() else "",
        }

    def document(self) -> Path | None:
        """The attachment most likely to be the invoice: a PDF before a photo before a
        spreadsheet, and never the signature logo when a real document is there."""
        rank = {".pdf": 0, ".png": 1, ".jpg": 1, ".jpeg": 1, ".webp": 1, ".xlsx": 2, ".csv": 3,
                ".html": 4, ".htm": 4, ".txt": 5}  # fmt: skip
        docs = [p for p in self.attachments if p.suffix.lower() in rank]
        big = [
            p
            for p in docs
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
            or p.stat().st_size > 30_000
        ]  # fmt: skip  small images are logos
        pool = big or docs or self.attachments
        return min(pool, key=lambda p: rank.get(p.suffix.lower(), 9)) if pool else None


def read_email(path: Path, attachments_dir: Path) -> Email:
    msg = BytesParser(policy=policy.default).parse(path.open("rb"))
    name, address = parseaddr(str(msg["From"] or ""))
    body = msg.get_body(preferencelist=("plain", "html"))
    saved = []
    for part in msg.iter_attachments():
        filename = Path(part.get_filename() or "attachment.bin").name  # never a path from mail
        target = attachments_dir / path.stem / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(part.get_payload(decode=True) or b"")
        saved.append(target)
    return Email(
        id=path.stem,
        sender=str(msg["From"] or ""),
        address=address,
        name=name or address,
        subject=str(msg["Subject"] or ""),
        date=str(msg["Date"] or ""),
        body=body.get_content().strip() if body else "",
        attachments=saved,
    )


def read_mailbox(folder: Path, attachments_dir: Path) -> list[Email]:
    files = sorted(Path(folder).glob("*.eml"))
    if not files:
        raise FileNotFoundError(f"No .eml files in {folder}")
    return [read_email(p, attachments_dir) for p in files]


# ---------------------------------------------------------------- Outlook .msg files


def read_msg(path: Path, attachments_dir: Path) -> Email:
    """An Outlook .msg file (what classic Outlook saves, or gives when you drag an email out):
    its sender, subject, text body and attachments."""
    import olefile

    def text(ole, stream: str) -> str:
        for suffix, codec in (("001F", "utf-16-le"), ("001E", "latin-1")):
            name = f"{stream}{suffix}"
            if ole.exists(name):
                return ole.openstream(name).read().decode(codec, errors="replace").rstrip("\x00")
        return ""

    saved = []
    with olefile.OleFileIO(str(path)) as ole:
        sender_name = text(ole, "__substg1.0_0C1A")
        address = text(ole, "__substg1.0_0C1F") or text(ole, "__substg1.0_5D01")
        subject = text(ole, "__substg1.0_0037")
        body = text(ole, "__substg1.0_1000")
        folders = {e[0] for e in ole.listdir() if e and e[0].startswith("__attach_version1.0_")}
        for folder in sorted(folders):
            data_name = f"{folder}/__substg1.0_37010102"
            if not ole.exists(data_name):
                continue  # an embedded message or a link, not a file
            filename = text(ole, f"{folder}/__substg1.0_3707") or text(
                ole, f"{folder}/__substg1.0_3704"
            )
            filename = Path(filename or "attachment.bin").name  # never a path from mail
            target = attachments_dir / path.stem / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(ole.openstream(data_name).read())
            saved.append(target)
    sender = f"{sender_name} <{address}>" if address else sender_name
    return Email(id=path.stem, sender=sender, address=address,
                 name=sender_name or address, subject=subject, date="", body=body.strip(),
                 attachments=saved)  # fmt: skip


MAIL_TYPES = {".eml", ".msg"}


def invoices_from_mail(path: Path, out: Path) -> list[str]:
    """An email file dropped on Mimic: its invoice (the best attachment), or its text when the
    invoice is written in the body. Returns the file names saved in `out`."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        reader = read_msg if path.suffix.lower() == ".msg" else read_email
        mail = reader(path, Path(tmp))
        from mimic.extract import DOC_TYPES

        doc = mail.document()
        if doc is not None and doc.suffix.lower() not in DOC_TYPES:
            doc = None  # a signature, a calendar invite...: read the text instead
        out.mkdir(parents=True, exist_ok=True)
        if doc is not None:
            name = f"{path.stem}-{doc.name}"
            (out / name).write_bytes(doc.read_bytes())
            return [name]
        if mail.body:
            name = f"{path.stem}.txt"
            (out / name).write_text(f"From: {mail.sender}\nSubject: {mail.subject}\n\n{mail.body}",
                                    encoding="utf-8")  # fmt: skip
            return [name]
    return []


# ---------------------------------------------------------------- an IMAP inbox (Gmail...)


def fetch_imap(host: str, user: str, password: str, out: Path, folder: str = "INBOX",
               days: int = 14, limit: int = 50) -> tuple[list[str], int]:  # fmt: skip
    """Invoices from the emails of the last `days` days that have an attachment or look like
    an invoice. Read-only: nothing is marked as read, moved or deleted. Returns the documents
    saved in `out` and how many emails were looked at."""
    import imaplib
    import tempfile
    import time as _time

    since = _time.strftime("%d-%b-%Y", _time.localtime(_time.time() - days * 86400))
    saved: list[str] = []
    with imaplib.IMAP4_SSL(host) as imap:
        imap.login(user, password)
        imap.select(folder, readonly=True)
        _, data = imap.search(None, "SINCE", since)
        ids = (data[0] or b"").split()[-limit:]
        with tempfile.TemporaryDirectory() as tmp:
            for msg_id in ids:
                _, parts = imap.fetch(msg_id, "(BODY.PEEK[])")
                raw = next((p[1] for p in parts if isinstance(p, tuple)), None)
                if not raw:
                    continue
                path = Path(tmp) / f"mail-{msg_id.decode()}.eml"
                path.write_bytes(raw)
                mail = read_email(path, Path(tmp) / "att")
                looks_like_invoice = re.search(
                    r"invoice|facture|bill|receipt|reçu", f"{mail.subject} {mail.body[:500]}", re.I
                )
                if mail.document() is None and not looks_like_invoice:
                    continue  # a newsletter, a meeting: not an invoice
                saved += invoices_from_mail(path, out)
    return saved, len(ids)
