import os

folder = "C:/Users/dusen/Documents/PhD/plr_effect"
paths = {
    'yield_total': os.path.join(folder, f'yield.csv'),
    'yield_summer': os.path.join(folder, f'yield_summer.csv'),
    'yield_winter': os.path.join(folder, f'yield_winter.csv'),
    'yield_summer_raw': os.path.join(folder, f'yield_summer_raw.xlsx'),
    'yield_winter_raw': os.path.join(folder, f'yield_winter_raw.xlsx'),
    'yield_summer_dif': os.path.join(folder, f'yield_summer_dif.csv'),
    'yield_winter_dif': os.path.join(folder, f'yield_winter_dif.csv'),
    'yield_winter_dif_nogreen': os.path.join(folder, f'yield_winter_dif_nogreen.csv'),
    'yield_summer_dif_nogreen': os.path.join(folder, f'yield_summer_dif_nogreen.csv'),
    'green_summer': os.path.join(folder, f'G:/My Drive/Dmitrii - Ph.D Thesis/Frost room Experiment Data/Yield/2023_1/green_fruit.xlsx'),
    'green_winter': os.path.join(folder, f'G:/My Drive/Dmitrii - Ph.D Thesis/Frost room Experiment Data/Yield/2024_1/green_fruit_extended.xlsx'),
    'chem_analysis': os.path.join(folder, f'fruit_quality.csv'),
    'licor': os.path.join(folder, f'licor.csv'),
    'yield_dunnett': os.path.join(folder, f'yield_dunnett.csv'),
    'fruit_dunnett': os.path.join(folder, f'fruit_dunnett.csv'),
    'quality_dunnett': os.path.join(folder, f'quality_dunnett.csv'),
    'licor_dif_dunnett': os.path.join(folder, f'licor_dif_dunnett.csv'),
    'par_summer': os.path.join(folder, f'par_summer_filled.csv'),
    'par_winter': os.path.join(folder, f'par_winter_filled.csv'),
    'par': os.path.join(folder, f'par.csv')
}