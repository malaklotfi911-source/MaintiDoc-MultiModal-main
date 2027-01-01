"""Etape 3 - Service de maintenance (simule) : historique, tickets, approbation.

Ce module contient TOUTE la logique de securite. Le serveur MCP ne fait que
l'appeler. Regles :
- chaque utilisateur a une cle API et une liste d'equipements autorises
  (controle des acces cote serveur) ;
- un ticket n'est cree qu'avec un jeton d'approbation signe (HMAC) qui est lie
  a l'utilisateur, a l'equipement et au CONTENU EXACT du ticket (titre + description) ;
- le jeton ne peut etre delivre que par l'etape d'approbation humaine
  (issue_approval_token). Le modele de langage n'a aucun outil pour le faire ;
- idempotence : le meme jeton, ou le meme contenu deja ouvert, ne cree jamais
  un deuxieme ticket ;
- journal minimal (table audit), sans stocker les cles ni les descriptions.
"""
import base64
import hashlib
import hmac
import json
import os
import sqlite3
import time
import unicodedata
import uuid
from contextlib import contextmanager
from pathlib import Path

TITLE_MAX = 120
DESC_MAX = 2000
TOKEN_TTL_SECONDS = 600  # un jeton d'approbation est valable 10 minutes

DEFAULT_DB = str(Path(__file__).parent / "maintenance.db")


class ServiceError(Exception):
    code = "erreur"


class AuthError(ServiceError):
    code = "non_authentifie"


class PermissionDenied(ServiceError):
    code = "acces_refuse"


class ApprovalError(ServiceError):
    code = "approbation_invalide"


class ValidationError(ServiceError):
    code = "donnees_invalides"


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    api_key_hash TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS equipment (
    equipment_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    family TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS permissions (
    user_id TEXT NOT NULL,
    equipment_id TEXT NOT NULL,
    PRIMARY KEY (user_id, equipment_id)
);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    equipment_id TEXT NOT NULL,
    date TEXT NOT NULL,
    event TEXT NOT NULL,
    technician TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    equipment_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ouvert',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    content_key TEXT NOT NULL,
    approval_jti TEXT NOT NULL UNIQUE
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ticket_ouvert_unique
    ON tickets(content_key) WHERE status = 'ouvert';
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    user_id TEXT,
    action TEXT NOT NULL,
    equipment_id TEXT,
    issue TEXT NOT NULL
);
"""


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _canon(text: str) -> str:
    """Forme canonique d'un texte : espaces multiples reduits a un seul."""
    return " ".join(text.split())


def content_digest(equipment_id: str, title: str, description: str) -> str:
    """Empreinte du contenu exact d'un ticket (equipement + titre + description)."""
    data = json.dumps([equipment_id, _canon(title), _canon(description)],
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _check_text(value, name, max_len, min_len=1):
    if not isinstance(value, str):
        raise ValidationError(f"{name} doit etre un texte")
    value = value.strip()
    if len(value) < min_len:
        raise ValidationError(f"{name} est vide")
    if len(value) > max_len:
        raise ValidationError(f"{name} depasse {max_len} caracteres")
    for ch in value:
        if unicodedata.category(ch) == "Cc" and ch not in "\n\t":
            raise ValidationError(f"{name} contient un caractere de controle interdit")
    return value


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class Service:
    def __init__(self, db_path: str = DEFAULT_DB, secret: str | None = None, now=time.time):
        secret = secret if secret is not None else os.getenv("MAINTIDOC_APPROVAL_SECRET")
        if not secret or len(secret) < 16:
            raise ValueError("Secret d'approbation manquant ou trop court "
                             "(variable MAINTIDOC_APPROVAL_SECRET, 16 caracteres minimum).")
        self._secret = secret.encode("utf-8")
        self._db_path = db_path
        self._now = now
        with self._db() as c:
            c.executescript(SCHEMA)

    # ------------------------------------------------------------------ base
    @contextmanager
    def _db(self):
        conn = sqlite3.connect(self._db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _iso(self, ts=None):
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts if ts is not None else self._now()))

    def _audit(self, user_id, action, equipment_id, issue):
        with self._db() as c:
            c.execute("INSERT INTO audit(ts, user_id, action, equipment_id, issue) VALUES (?,?,?,?,?)",
                      (self._iso(), user_id, action, equipment_id, issue))

    # ------------------------------------------------------- identite et droits
    def authenticate(self, api_key) -> str:
        if not api_key or not isinstance(api_key, str):
            self._audit(None, "authentification", None, "refuse")
            raise AuthError("Cle API manquante ou invalide")
        h = hash_key(api_key)
        with self._db() as c:
            rows = c.execute("SELECT user_id, api_key_hash FROM users").fetchall()
        for row in rows:
            if hmac.compare_digest(row["api_key_hash"], h):
                return row["user_id"]
        self._audit(None, "authentification", None, "refuse")
        raise AuthError("Cle API manquante ou invalide")

    def _require_access(self, user_id, equipment_id, action):
        """Meme message pour 'equipement inconnu' et 'non autorise' (pas d'enumeration)."""
        with self._db() as c:
            ok = c.execute("SELECT 1 FROM permissions WHERE user_id=? AND equipment_id=?",
                           (user_id, equipment_id)).fetchone()
        if not ok:
            self._audit(user_id, action, equipment_id, "refuse")
            raise PermissionDenied("Acces refuse a cet equipement")

    # --------------------------------------------------------------- lecture
    def get_equipment_history(self, user_id, equipment_id):
        self._require_access(user_id, equipment_id, "historique")
        with self._db() as c:
            rows = c.execute("SELECT date, event, technician FROM history "
                             "WHERE equipment_id=? ORDER BY date DESC, id DESC",
                             (equipment_id,)).fetchall()
        self._audit(user_id, "historique", equipment_id, "ok")
        return [dict(r) for r in rows]

    def get_open_tickets(self, user_id, equipment_id):
        self._require_access(user_id, equipment_id, "tickets_ouverts")
        with self._db() as c:
            rows = c.execute("SELECT id, title, description, created_by, created_at FROM tickets "
                             "WHERE equipment_id=? AND status='ouvert' ORDER BY id",
                             (equipment_id,)).fetchall()
        self._audit(user_id, "tickets_ouverts", equipment_id, "ok")
        return [self._ticket_dict(r, equipment_id) for r in rows]

    @staticmethod
    def _ticket_dict(r, equipment_id):
        return {"ticket_id": f"TCK-{r['id']:04d}", "equipment_id": equipment_id,
                "title": r["title"], "description": r["description"],
                "created_by": r["created_by"], "created_at": r["created_at"]}

    # ------------------------------------------------- approbation (humaine)
    def issue_approval_token(self, user_id, equipment_id, title, description):
        """A appeler UNIQUEMENT apres un 'oui' explicite de l'utilisateur.

        Le jeton est lie a l'utilisateur, a l'equipement et au contenu exact.
        Cette methode n'est pas exposee par le serveur MCP."""
        title = _check_text(title, "title", TITLE_MAX)
        description = _check_text(description, "description", DESC_MAX)
        self._require_access(user_id, equipment_id, "approbation")
        payload = {"uid": user_id, "eq": equipment_id,
                   "digest": content_digest(equipment_id, title, description),
                   "jti": uuid.uuid4().hex, "exp": int(self._now()) + TOKEN_TTL_SECONDS}
        body = _b64(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        sig = hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).hexdigest()
        self._audit(user_id, "approbation", equipment_id, "jeton_emis")
        return f"{body}.{sig}"

    def _verify_token(self, token, user_id, equipment_id, title, description):
        try:
            body, sig = token.split(".", 1)
            expected = hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                raise ApprovalError("Jeton d'approbation invalide")
            payload = json.loads(_unb64(body))
        except ApprovalError:
            raise
        except Exception:
            raise ApprovalError("Jeton d'approbation invalide")
        if payload.get("exp", 0) < self._now():
            raise ApprovalError("Jeton d'approbation expire")
        if payload.get("uid") != user_id:
            raise ApprovalError("Ce jeton appartient a un autre utilisateur")
        if payload.get("eq") != equipment_id:
            raise ApprovalError("Ce jeton concerne un autre equipement")
        if payload.get("digest") != content_digest(equipment_id, title, description):
            raise ApprovalError("Le contenu du ticket ne correspond pas a ce qui a ete approuve")
        return payload

    # --------------------------------------------------------------- creation
    def create_ticket(self, user_id, equipment_id, title, description, approval_token):
        title = _check_text(title, "title", TITLE_MAX)
        description = _check_text(description, "description", DESC_MAX)
        if not isinstance(approval_token, str) or not approval_token:
            self._audit(user_id, "creation_ticket", equipment_id, "refuse_sans_jeton")
            raise ApprovalError("Approbation humaine obligatoire : jeton manquant")
        self._require_access(user_id, equipment_id, "creation_ticket")
        try:
            payload = self._verify_token(approval_token, user_id, equipment_id, title, description)
        except ApprovalError:
            self._audit(user_id, "creation_ticket", equipment_id, "refuse_jeton")
            raise
        jti = payload["jti"]
        key = content_digest(equipment_id, title, description)
        with self._db() as c:
            # 1) meme jeton deja utilise : on renvoie le meme ticket (nouvel essai sans danger)
            row = c.execute("SELECT * FROM tickets WHERE approval_jti=?", (jti,)).fetchone()
            if row:
                result = dict(self._ticket_dict(row, equipment_id), statut="deja_cree")
                outcome = "rejeu_meme_ticket"
            else:
                # 2) meme contenu deja ouvert : pas de doublon
                row = c.execute("SELECT * FROM tickets WHERE content_key=? AND status='ouvert'",
                                (key,)).fetchone()
                if row:
                    result = dict(self._ticket_dict(row, equipment_id), statut="doublon_evite")
                    outcome = "doublon_evite"
                else:
                    try:
                        cur = c.execute(
                            "INSERT INTO tickets(equipment_id, title, description, created_by, "
                            "created_at, content_key, approval_jti) VALUES (?,?,?,?,?,?,?)",
                            (equipment_id, title, description, user_id, self._iso(), key, jti))
                        row = c.execute("SELECT * FROM tickets WHERE id=?", (cur.lastrowid,)).fetchone()
                        result = dict(self._ticket_dict(row, equipment_id), statut="cree")
                        outcome = "cree"
                    except sqlite3.IntegrityError:  # course entre deux appels : on relit
                        row = c.execute("SELECT * FROM tickets WHERE approval_jti=? OR "
                                        "(content_key=? AND status='ouvert')", (jti, key)).fetchone()
                        result = dict(self._ticket_dict(row, equipment_id), statut="doublon_evite")
                        outcome = "doublon_evite"
        self._audit(user_id, "creation_ticket", equipment_id, outcome)
        return result


# ------------------------------------------------------------ donnees de demo
DEMO_KEYS = {"tech_amine": "demo-key-amine", "tech_sara": "demo-key-sara"}  # DEMO UNIQUEMENT


def seed_demo(service: Service):
    """Remplit la base avec 2 familles d'equipements et 2 techniciens (donnees fictives)."""
    with service._db() as c:
        for uid, key in DEMO_KEYS.items():
            c.execute("INSERT OR IGNORE INTO users(user_id, api_key_hash) VALUES (?,?)",
                      (uid, hash_key(key)))
        equipements = [("EQ-1001", "Pompe hydraulique P-100", "pompes"),
                       ("EQ-1002", "Pompe hydraulique P-200", "pompes"),
                       ("EQ-2001", "Compresseur C-300", "compresseurs")]
        for e in equipements:
            c.execute("INSERT OR IGNORE INTO equipment VALUES (?,?,?)", e)
        for uid, eq in [("tech_amine", "EQ-1001"), ("tech_amine", "EQ-1002"), ("tech_sara", "EQ-2001")]:
            c.execute("INSERT OR IGNORE INTO permissions VALUES (?,?)", (uid, eq))
        if not c.execute("SELECT 1 FROM history LIMIT 1").fetchone():
            c.executemany("INSERT INTO history(equipment_id, date, event, technician) VALUES (?,?,?,?)", [
                ("EQ-1001", "2026-09-12", "Remplacement du joint d'etancheite", "tech_amine"),
                ("EQ-1001", "2026-11-03", "Fuite d'huile constatee au niveau du raccord", "tech_amine"),
                ("EQ-1002", "2026-10-20", "Controle de pression : valeurs normales", "tech_amine"),
                ("EQ-2001", "2026-08-30", "Vidange et changement du filtre a air", "tech_sara"),
                ("EQ-2001", "2026-12-01", "Vibrations anormales au demarrage", "tech_sara"),
            ])


def default_service() -> Service:
    """Service de production locale : base maintenance.db, donnees de demo si vide."""
    s = Service(os.getenv("MAINTIDOC_DB", DEFAULT_DB))
    seed_demo(s)
    return s
