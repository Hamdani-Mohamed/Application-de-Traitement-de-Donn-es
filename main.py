from auth_app import SecureAuthSystem
from data_app import SecureAuthSystem


def main():
    """Fonction principale pour démarrer l'application"""
    print("🔐 Lancement du système d'authentification sécurisée...")

    # Démarre avec l'authentification
    auth_system = SecureAuthSystem()
    auth_system.run()

if __name__ == "__main__":
    main()
