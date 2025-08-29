from PyLTSpice import SimRunner
from PyLTSpice import SpiceEditor
from PyLTSpice.LTSteps import LTSpiceLogReader
from PyLTSpice import RawRead
import re

import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt
import os, shutil
import json
import numpy as np
from numpy import ndarray

# from matplotlib import pyplot as plt

TRACES_NAMES = {
    "vin": "V(in)",
    "vout": "V(out)",
    "vplus": "V(+)",
    "vminus": "V(-)",
    "iplus": "Ib(Q+)",
    "iout": "I(Rout)",
    "+vcc": "V(+vcc)",
    "-vcc": "V(-vcc)",
}
SIMULATIONS_INSTRUCTIONS = {
    "ac_default_measurements": ".ac dec 10000 1 100meg",
    "ac_output_resistance": ".ac dec 51 1 100meg",
    "ac_psrr_postive": ".ac dec 51 1 100meg",
    "ac_psrr_negative": ".ac dec 51 1 100meg",
    "ac_common_gain": ".ac dec 51 1 100meg",
    "tran_default_measurements": ".tran 0 5m 0 0.1u",
    "tran_slew_rate": ".tran 0 6m 3m 0.1u",
    "tran_voltage_saturation": ".tran 0 5m 0 0.1u",
    "tran_thd_1khz": [".tran 0 5m 0 0.1u", f".FOUR 1khz 51 {TRACES_NAMES['vout']}"],
    "tran_thd_20khz": [".tran 0 5m 0 0.1u", f".FOUR 20khz 51 {TRACES_NAMES['vout']}"],
}

COMPONENTS_NAMES = {
    "Vin": "Vin",
    "Vout": "Vout",
    "+Vcc": "V1",
    "-Vcc": "V2",
    "R1_feedback": "R1",
    "R2_feedback": "R2",
}
COMPONENTS_VALUES = {
    "Vin_output_resistance": 0,
    "Vout_output_resistance": "AC 1",
    "Vin_psrr_positive": 0,
    "+Vcc_psrr_positive": "15 AC 0.1",
    "Vin_psrr_negative": 0,
    "-Vcc_psrr_negative": "15 AC 0.1",
    "Vin_voltage_saturation": "SINE(0 50 1k 0 0 0)",
    "Vin_voltage_thd_1khz": "SINE(0 0.5 1k 0 0 0)",
    "Vin_voltage_thd_20khz": "SINE(0 0.5 20k 0 0 0)",
    "Vin_slew_rate": "PULSE(-0.9 0.9 0 1p 1p 500us 1ms)",
}

FILES_PATHS = [
    "LTSpice Files/Base.asc",
    "LTSpice Files/Carga Ativa.asc",
    "LTSpice Files/fonte 1.asc",
]


def geet_node_from_trace_name(trace_name):
    match = re.search(r"\(([^)]+)\)", trace_name)

    if match:
        return match.group(1)
    return ""


def get_most_frequent_number(arr, tolerance):
    npArr = np.array(arr)
    unique_numbers = np.unique(npArr)

    counts = [np.sum(np.abs(npArr - num) <= tolerance) for num in unique_numbers]

    most_frequent_idx = np.argmax(counts)
    most_frequent_num = unique_numbers[most_frequent_idx]

    return most_frequent_num


def measure_gain(
    Vin: ndarray,
    Vout: ndarray,
    Vplus: ndarray,
    Vminus: ndarray,
) -> tuple[float, float, ndarray, ndarray]:
    open_loop = np.abs(Vout / (Vplus - Vminus))
    closed_loop = np.abs(Vout / Vin)

    Ad = float(open_loop[0])
    Admf = float(closed_loop[0])

    return (Ad, Admf, open_loop, closed_loop)  # Values at 1 Hz


def measure_band_width(
    open_loop: ndarray,
    closed_loop: ndarray,
    time: ndarray,
    Ad: float,
    Admf: float,
) -> tuple[float, float]:
    open_loop_db = 20 * np.log10(open_loop)
    closed_loop_db = 20 * np.log10(closed_loop)
    Ad_db = 20 * np.log10(Ad)
    Admf_db = 20 * np.log10(Admf)

    idx_ma = int(np.abs((open_loop_db - (Ad_db - 3))).argmin())  # 3 db decay
    idx_mf = int(np.abs((closed_loop_db - (Admf_db - 3))).argmin())  # 3 db decay

    Bw = float(np.abs(time[idx_ma]))
    Bwmf = float(np.abs(time[idx_mf]))

    return (Bw, Bwmf)


def measure_input_resistance(Vplus, Iplus, feedback_amount) -> tuple[float, float]:
    Rif = float(np.abs(Vplus / Iplus)[0])
    Ri = float(Rif / feedback_amount)

    return (Ri, Rif)


def ac_simulation(
    LTC: SimRunner,
    netlist: SpiceEditor,
):
    netlist.reset_netlist()
    netlist.add_instructions(SIMULATIONS_INSTRUCTIONS["ac_default_measurements"])

    LTC.run(netlist)

    Ad = 0
    Admf = 0
    Bw = 0
    Bwmf = 0
    Ri = 0
    Rif = 0
    feedback_amount = 0
    for raw, _ in LTC:
        raw_data = RawRead(raw)

        Vin = np.array(raw_data.get_trace(TRACES_NAMES["vin"]).get_wave())
        Vout = np.array(raw_data.get_trace(TRACES_NAMES["vout"]).get_wave())
        Vplus = np.array(raw_data.get_trace(TRACES_NAMES["vplus"]).get_wave())
        Vminus = np.array(raw_data.get_trace(TRACES_NAMES["vminus"]).get_wave())
        Iplus = np.array(raw_data.get_trace(TRACES_NAMES["iplus"]).get_wave())
        time = np.array(raw_data.get_axis())

        (Ad, Admf, open_loop, closed_loop) = measure_gain(
            Vin=Vin, Vout=Vout, Vplus=Vplus, Vminus=Vminus
        )
        (Bw, Bwmf) = measure_band_width(
            open_loop, closed_loop, Ad=Ad, Admf=Admf, time=time
        )

        beta = float(np.abs(Vminus / Vout)[0])  # Value at 1 Hz
        feedback_amount = 1 + Ad * beta

        (Ri, Rif) = measure_input_resistance(
            Vplus=Vplus, Iplus=Iplus, feedback_amount=feedback_amount
        )

    return (Ad, Admf, Bw, Bwmf, Ri, Rif, feedback_amount)


def ac_simulation_output_resistance(
    LTC: SimRunner,
    netlist: SpiceEditor,
    feedback_amount: float,
):
    netlist.reset_netlist()
    netlist.add_instructions(SIMULATIONS_INSTRUCTIONS["ac_output_resistance"])
    netlist.set_element_model(
        COMPONENTS_NAMES["Vin"], COMPONENTS_VALUES["Vin_output_resistance"]
    )
    netlist.set_element_model(
        COMPONENTS_NAMES["Vout"], COMPONENTS_VALUES["Vout_output_resistance"]
    )

    LTC.run(netlist)

    Ro = 0
    Rof = 0
    for raw, _ in LTC:
        raw_data = RawRead(raw)

        Vout = np.array(raw_data.get_trace(TRACES_NAMES["vout"]).get_wave())
        Iout = np.array(raw_data.get_trace(TRACES_NAMES["iout"]).get_wave())

        Rof = float(np.abs(Vout / Iout)[0])
        Ro = float(Rof * feedback_amount)

    return (Ro, Rof)


def ac_simulation_psrr_positive(
    LTC: SimRunner,
    netlist: SpiceEditor,
):
    netlist.reset_netlist()
    netlist.add_instructions(SIMULATIONS_INSTRUCTIONS["ac_psrr_postive"])
    netlist.set_element_model(
        COMPONENTS_NAMES["Vin"], COMPONENTS_VALUES["Vin_psrr_positive"]
    )
    netlist.set_element_model(
        COMPONENTS_NAMES["+Vcc"], COMPONENTS_VALUES["+Vcc_psrr_positive"]
    )

    LTC.run(netlist)

    psrr_positive = 0
    for raw, _ in LTC:
        raw_data = RawRead(raw)

        Vout = np.array(raw_data.get_trace(TRACES_NAMES["vout"]).get_wave())
        Vcc_plus = np.array(raw_data.get_trace(TRACES_NAMES["+vcc"]).get_wave())

        psrr_positive = 20 * np.log10((Vcc_plus / Vout)[0])  # Value at 1 Hz

    return float(np.real(psrr_positive))


def ac_simulation_psrr_negative(
    LTC: SimRunner,
    netlist: SpiceEditor,
):
    netlist.reset_netlist()
    netlist.add_instructions(SIMULATIONS_INSTRUCTIONS["ac_psrr_negative"])
    netlist.set_element_model(
        COMPONENTS_NAMES["Vin"], COMPONENTS_VALUES["Vin_psrr_negative"]
    )
    netlist.set_element_model(
        COMPONENTS_NAMES["-Vcc"], COMPONENTS_VALUES["-Vcc_psrr_negative"]
    )

    LTC.run(netlist)

    psrr_negative = 0
    for raw, _ in LTC:
        raw_data = RawRead(raw)

        Vout = np.array(raw_data.get_trace(TRACES_NAMES["vout"]).get_wave())
        Vcc_minus = np.array(raw_data.get_trace(TRACES_NAMES["-vcc"]).get_wave())

        psrr_negative = 20 * np.log10((Vcc_minus / Vout)[0])  # Value at 1 Hz

    return float(np.real(psrr_negative))


def ac_simulation_common_gain(LTC: SimRunner, netlist: SpiceEditor, Ad: float):
    netlist.reset_netlist()

    content = netlist.netlist.copy()
    Vin_node = geet_node_from_trace_name(TRACES_NAMES["vin"])
    Vminus_node = geet_node_from_trace_name(TRACES_NAMES["vminus"])
    info_R1_feedback = netlist.get_component_info(COMPONENTS_NAMES["R1_feedback"])

    content[
        info_R1_feedback["line"]
    ] = f"{info_R1_feedback['designator']} {Vminus_node} {Vin_node} {info_R1_feedback['value']}\n"

    test_file_name = "temp.net"
    with open(test_file_name, "w", encoding="utf-8") as temp_file:
        temp_file.write("".join(content))

    newNetlist = SpiceEditor(test_file_name)
    newNetlist.add_instruction(SIMULATIONS_INSTRUCTIONS["ac_common_gain"])
    LTC.run(newNetlist)

    Ac = 0
    Acmf = 0

    for raw, _ in LTC:
        raw_data = RawRead(raw)

        R1_feedback = newNetlist.get_component_floatvalue(
            COMPONENTS_NAMES["R1_feedback"]
        )
        R2_feedback = newNetlist.get_component_floatvalue(
            COMPONENTS_NAMES["R2_feedback"]
        )

        Vout = np.array(raw_data.get_trace(TRACES_NAMES["vout"]).get_wave())

        Acmf = np.real(Vout[0])
        Ac = (2 * (1 + Ad * R1_feedback) * Acmf) / (
            2 * R2_feedback + R1_feedback * Acmf
        )

    if os.path.exists(test_file_name):
        os.remove(test_file_name)

    return (float(Ac), float(Acmf))


def tran_simulation_thd(
    LTC: SimRunner, netlist: SpiceEditor
) -> tuple[float, float, float]:
    netlist.reset_netlist()
    netlist.add_instructions(
        *SIMULATIONS_INSTRUCTIONS["tran_thd_1khz"],
    )
    netlist.set_element_model(
        COMPONENTS_NAMES["Vin"], COMPONENTS_VALUES["Vin_voltage_thd_1khz"]
    )
    LTC.run(netlist=netlist)

    netlist.reset_netlist()
    netlist.set_element_model(
        COMPONENTS_NAMES["Vin"], COMPONENTS_VALUES["Vin_voltage_thd_20khz"]
    )
    netlist.add_instructions(
        *SIMULATIONS_INSTRUCTIONS["tran_thd_20khz"],
    )
    LTC.run(netlist=netlist)

    Voffset: float = 0
    thd_1khz: float = 0
    thd_20khz: float = 0
    for idx, (_, log) in enumerate(LTC):
        logData = LTSpiceLogReader(log)

        fourierData = logData["fourier"]
        key = list(fourierData.keys())[0]
        fourierAnalysis = fourierData[key][1][TRACES_NAMES["vout"]][0]

        if idx == 0:
            Voffset = float(fourierAnalysis["dc"])
            thd_1khz = float(fourierAnalysis["thd"])
        else:
            thd_20khz = float(fourierAnalysis["thd"])

    return (Voffset, thd_1khz, thd_20khz)


def tran_simulation_voltage_sat(
    LTC: SimRunner, netlist: SpiceEditor
) -> tuple[float, float]:
    netlist.reset_netlist()
    netlist.add_instructions(SIMULATIONS_INSTRUCTIONS["tran_voltage_saturation"])
    netlist.set_element_model(
        COMPONENTS_NAMES["Vin"], COMPONENTS_VALUES["Vin_voltage_saturation"]
    )

    LTC.run(netlist=netlist)

    Vsat_plus: float = 0
    Vsat_minus: float = 0
    for raw, _ in LTC:
        raw_data = RawRead(raw)

        Vout = np.array(raw_data.get_trace(TRACES_NAMES["vout"]).get_wave())
        Vsat_plus = float(Vout.max())
        Vsat_minus = float(Vout.min())

    return (Vsat_plus, Vsat_minus)


def tran_simulation_slew_rate(LTC: SimRunner, netlist: SpiceEditor) -> float:
    netlist.reset_netlist()
    netlist.add_instructions(SIMULATIONS_INSTRUCTIONS["tran_slew_rate"])
    netlist.set_element_model(
        COMPONENTS_NAMES["Vin"], COMPONENTS_VALUES["Vin_slew_rate"]
    )

    LTC.run(netlist=netlist)

    slew_rate: float = 0
    for raw, _ in LTC:
        raw_data = RawRead(raw)

        Vout = np.array(raw_data.get_trace(TRACES_NAMES["vout"]).get_wave())

        mean_value = Vout.mean()
        max_value = Vout.max()
        min_value = Vout.min()

        superior_limit_value = (mean_value + max_value) / 2
        inferior_limit_value = (mean_value + min_value) / 2

        starting_index = np.argmax(Vout <= inferior_limit_value)
        superior_limit_idx = np.argmax(Vout[starting_index:] >= superior_limit_value)
        inferior_limit_idx = np.argmax(Vout[starting_index:] >= inferior_limit_value)

        time = raw_data.get_axis()
        slew_rate = (Vout[superior_limit_idx] - Vout[inferior_limit_idx]) / (
            time[superior_limit_idx] - time[inferior_limit_idx]
        )

    return float(slew_rate)


def get_simulation_results(file_path, force=False, file_cleanup=True):
    '''
    Recebe o local de um arquivo .asc e retorna um objeto com os valores das medições
    Tenta primeiro ver se o resultado já existe salco, se não, cria um novo arquivo
    'force' simula independentemente se existe ou não resultado salvo 
    '''
    # Pega nome do arquivo
    new_file_path = file_path.split("/")

    file_name: str = new_file_path[-1].split(".")[0]
    new_file_path[-1] = file_name

    # Checa se o arquivo existe
    if os.path.exists(f"{'/'.join(new_file_path)}.json") and not force:
        with open(f"{'/'.join(new_file_path)}.json", "r", encoding="utf-8") as infile:
            result = json.load(infile)
        return result


    # Simula
    LTC = SimRunner(output_folder="/".join(new_file_path))
    LTC.create_netlist(file_path)
    netlist = SpiceEditor(f"{'/'.join(new_file_path)}.net")

    (Voffset, thd_1khz, thd_20khz) = tran_simulation_thd(LTC=LTC, netlist=netlist)
    (Vsat_plus, Vsat_minus) = tran_simulation_voltage_sat(LTC=LTC, netlist=netlist)
    slew_rate = tran_simulation_slew_rate(LTC=LTC, netlist=netlist)

    (Ad, Admf, Bw, Bwmf, Ri, Rif, feedback_amount) = ac_simulation(
        LTC=LTC, netlist=netlist
    )
    (Ro, Rof) = ac_simulation_output_resistance(
        LTC=LTC, netlist=netlist, feedback_amount=feedback_amount
    )
    psrr_positive = ac_simulation_psrr_positive(LTC=LTC, netlist=netlist)
    psrr_negative = ac_simulation_psrr_negative(LTC=LTC, netlist=netlist)

    (Ac, Acmf) = ac_simulation_common_gain(LTC=LTC, netlist=netlist, Ad=Ad)

    # Formata resultado
    result = {
        "Ganho de Malha Aberta (V/V)": Ad,
        "Ganha de Malha Fechada (V/V)": Admf,
        "Largura de Banda de Malha Aberta (Hz)": Bw,
        "Largura de Banda de Malha Fechada (Hz)": Bwmf,
        "Ganho de Modo Comum de Malha Aberta": Ac,
        "Ganho de Modo Comum de Malha Fechada": Acmf,
        "CMRR (V/V)": Ad / Ac,
        "Tensão de Offset (V)": Voffset,
        "Slew Rate (V/us)": slew_rate / 1e6,  # Per microseconds
        "Distorção Harmônica em 1kHz (%)": thd_1khz,
        "Distorção Harmônica em 20kHz (%)": thd_20khz,
        "Resistência de Entrada de Malha Aberta (Ohm)": Ri,
        "Resistência de Entrada de Malha Fechada (Ohm)": Rif,
        "PSRR da Fonte Positiva (db)": psrr_positive,
        "PSRR da Fonte Negativa (db)": psrr_negative,
        "Resistência de Saída de Malha Aberta (Ohm)": Ro,
        "Resistência de Saída de Malha Fechada (Ohm)": Rof,
        "Tensão de Saturação Positiva (V)": Vsat_plus,
        "Tensão de Saturação Negativa (V)": Vsat_minus,
        "Quantidade de Realimentação": feedback_amount,
    }

    # Salva resultado
    json_object = json.dumps(result, indent=0, ensure_ascii=False)
    with open(f"{'/'.join(new_file_path)}.json", "w", encoding="utf-8") as outfile:
        outfile.write(json_object)

    # Exlui arquivos usados na simulação
    if file_cleanup:
        LTC.file_cleanup()
        # Deleta a pasta e os arquivos dentro dela
        shutil.rmtree("/".join(new_file_path))
        # Pega apenas os aqrquivos, e não as pastas
        files_without_folders = [file for file in os.listdir("/".join(new_file_path[:-1])) if not os.path.isdir(f"{'/'.join(new_file_path[:-1])}/{file}")]
        for file in files_without_folders:
            if (not file.endswith(".asc")) and (not file.endswith(".json")):
                os.remove(f"{'/'.join(new_file_path[:-1])}/{file}")

    return result

def plot_heatmap(objetos, nomes, title):
    '''
    Entra com um array de objetos e plota um heatmap com os valores relativos por coluna
    '''
    # Transforma objeto em dataframe
    keys = objetos[0].keys()

    dfs = [pd.DataFrame([objeto[key] for key in keys], index=list(keys), columns=[nome]).T for (objeto, nome) in zip(objetos, nomes)]

    # concatena df
    df_estagio_de_entrada = pd.concat(dfs)

    # Plota heatmap com valores relativos por coluna mas com valores reais anotados
    plt.figure(figsize=(15, 5))

    # Calcula cores do heatmap
    cores = (df_estagio_de_entrada.abs()/df_estagio_de_entrada.abs().max()).T
    df_cores_calculos = df_estagio_de_entrada.apply(lambda x: (-x.max(), x.min(), x.max(), 0), axis=1)
    # 0-> quanto mais perto do 0 melhor, 1 -> quanto mais negativo melhor, 2 -> quanto maior melhor, 3-> Neutro
    preference =    [2, # Ganho malha aberta
                    2, # Ganho malha fechada
                    2, # Largura de banda malha aberta
                    2, # Largura de banda malha fechada
                    0, # Ganho modo comum malha aberta
                    0, # Ganho modo comum malha fechada
                    1, # CMRR
                    0, # Tensão de offset
                    2, # Slew rate
                    0, # Distorção harmônica 1kHz
                    0, # Distorção harmônica 20kHz
                    2, # Resistência de entrada malha aberta
                    2, # Resistência de entrada malha fechada
                    2, # PSRR fonte positiva
                    2, # PSRR fonte negativa
                    0, # Resistência de saída malha aberta
                    0, # Resistência de saída malha fechada
                    2, # Tensão de saturação positiva
                    1, # Tensão de saturação negativa
                    3, # Quantidade de realimentação
                    ]
    def divide_max(x): return x/x.max()
    def sum_to_min_0(x): return x + x.min() if x.min() < 0 else x
    def normalize_max(x): return divide_max(x)
    def normalize_min(x): return divide_max(sum_to_min_0(-x)) #divide_max(-(x-x.max()))
    def dist_zero(x): return divide_max(1/((x-0).abs()))
    def neutro(x): return x/x
    functions = [dist_zero, normalize_min, normalize_max, neutro]
    temp = []
    for i in range(len(df_estagio_de_entrada.T.values)):
        temp.append(functions[preference[i]](df_estagio_de_entrada.T.iloc[i]))
    cores = pd.concat(temp, axis=1).T
    # display(cores)

    # Plot
    heatmap = sns.heatmap(cores, annot=df_estagio_de_entrada.T, cmap='coolwarm',
             fmt='.5f', vmin=0, vmax=1, linecolor='black', linewidths=0.1,
             cbar_kws={'ticks': [0, 0.5, 1], 'label': 'Valores relativos dos módulos', 'orientation': 'vertical'})
    plt.title(title)
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_ticklabels(['Pior', 'Médio', 'Melhor'])
    plt.show()

    return