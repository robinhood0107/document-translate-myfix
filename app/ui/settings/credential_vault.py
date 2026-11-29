import keyring


class CredentialVaultUnavailable(Exception):
    pass


_NATIVE_BACKENDS = {
    ("keyring.backends.Windows", "WinVaultKeyring"),
    ("keyring.backends.macOS", "Keyring"),
    ("keyring.backends.SecretService", "Keyring"),
    ("keyring.backends.libsecret", "Keyring"),
    ("keyring.backends.kwallet", "DBusKeyring"),
    ("keyring.backends.kwallet", "DBusKeyringKWallet4"),
}


def _backend():
    try:
        backend = keyring.get_keyring()
        if (type(backend).__module__, type(backend).__name__) not in _NATIVE_BACKENDS:
            raise CredentialVaultUnavailable
        return backend
    except Exception:
        raise CredentialVaultUnavailable from None


def read_secret(service: str, username: str) -> str | None:
    try:
        return _backend().get_password(service, username)
    except Exception:
        raise CredentialVaultUnavailable from None


def write_secret(service: str, username: str, value: str) -> None:
    try:
        backend = _backend()
        backend.set_password(service, username, value)
        if backend.get_password(service, username) != value:
            raise CredentialVaultUnavailable
    except Exception:
        raise CredentialVaultUnavailable from None


def delete_secret(service: str, username: str) -> None:
    try:
        backend = _backend()
        if backend.get_password(service, username) is None:
            return
        backend.delete_password(service, username)
        if backend.get_password(service, username) is not None:
            raise CredentialVaultUnavailable
    except Exception:
        raise CredentialVaultUnavailable from None
