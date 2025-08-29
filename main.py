from imports import get_simulation_results, plot_heatmap


def main():
    # Carrega resultado das simulações
    results = get_simulation_results(
        output_folder="output",
        files_paths=[
            "input/Base.asc",
            "input/Carga Ativa.asc",
            "input/fonte 1.asc",
            "input/fonte 2.asc",
            "input/resistores diferenciais.asc",
        ],
    )

    plot_heatmap(
        results,
        nomes=[
            "Base",
            "Carga Ativa",
            "Fonte Zener",
            "Fonte Widlar",
            "Resistores Diferenciais 30 Ohm",
        ],
        title="Estágio de Entrada",
    )


if __name__ == "__main__":
    main()
