import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.signal import windows
import matplotlib.patches as mpatches

# ==================== DEFINICIONES INICIALES ====================
fs = 1000  # Frecuencia de muestreo
t = np.linspace(0, 1, fs)

print("="*70)
print("APLICACIÓN DE LA TRANSFORMADA RÁPIDA DE FOURIER (FFT)")
print("="*70)

# ==================== EJEMPLO 1: FFT DE UNA SEÑAL SIMPLE ====================
print("\n" + "="*70)
print("EJEMPLO 1: FFT de una Señal Senoidal Simple (10 Hz)")
print("="*70)

f1 = 10  # 10 Hz
senal1 = np.sin(2 * np.pi * f1 * t)

# Calcular FFT
espectro1 = fft(senal1)
magnitudes1 = np.abs(espectro1) / len(senal1)
frecuencias1 = fftfreq(len(senal1), 1/fs)
fase1 = np.angle(espectro1)

print(f"\nSignal Properties:")
print(f"  • Frecuencia: {f1} Hz")
print(f"  • Longitud de la FFT: {len(espectro1)}")
print(f"  • Resolución de Frecuencia: {fs/len(senal1):.2f} Hz")

# GRÁFICA 1: FFT BÁSICO
fig1 = plt.figure(figsize=(16, 10))
gs1 = fig1.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

# Dominio del tiempo
ax1 = fig1.add_subplot(gs1[0, :])
ax1.plot(t, senal1, linewidth=2.5, color='#1f77b4', label=f'Señal {f1} Hz')
ax1.fill_between(t, senal1, alpha=0.2, color='#1f77b4')
ax1.set_title("Dominio del Tiempo: Señal Senoidal 10 Hz", fontsize=14, fontweight='bold', pad=15)
ax1.set_xlabel("Tiempo (s)", fontsize=12, fontweight='bold')
ax1.set_ylabel("Amplitud", fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(fontsize=11)
ax1.set_xlim(0, 1)

# Espectro de Magnitud (Ambos lados)
ax2 = fig1.add_subplot(gs1[1, 0])
ax2.plot(frecuencias1, magnitudes1, linewidth=2, color='#ff7f0e', label='Espectro')
ax2.fill_between(frecuencias1, magnitudes1, alpha=0.3, color='#ff7f0e')
ax2.axvline(x=f1, color='red', linestyle='--', linewidth=2.5, label=f'Pico: {f1} Hz')
ax2.axvline(x=-f1, color='red', linestyle='--', linewidth=2.5, label=f'Pico: -{f1} Hz')
ax2.set_title("Espectro de Magnitud (Ambos Lados)", fontsize=13, fontweight='bold')
ax2.set_xlabel("Frecuencia (Hz)", fontsize=11, fontweight='bold')
ax2.set_ylabel("Magnitud", fontsize=11, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.legend(fontsize=10)
ax2.set_xlim(-100, 100)

# Espectro de Magnitud (Solo frecuencias positivas)
ax3 = fig1.add_subplot(gs1[1, 1])
idx_pos = frecuencias1 >= 0
ax3.plot(frecuencias1[idx_pos], magnitudes1[idx_pos], linewidth=2.5, color='#2ca02c', marker='o', markersize=4)
ax3.fill_between(frecuencias1[idx_pos], magnitudes1[idx_pos], alpha=0.3, color='#2ca02c')
ax3.axvline(x=f1, color='red', linestyle='--', linewidth=2.5, label=f'Pico: {f1} Hz')
ax3.set_title("Espectro de Magnitud (Solo Positivas)", fontsize=13, fontweight='bold')
ax3.set_xlabel("Frecuencia (Hz)", fontsize=11, fontweight='bold')
ax3.set_ylabel("Magnitud", fontsize=11, fontweight='bold')
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.set_xlim(0, 100)
ax3.legend(fontsize=10)

# Espectro en dB
ax4 = fig1.add_subplot(gs1[2, 0])
magnitudes_db = 20 * np.log10(magnitudes1 + 1e-10)
ax4.plot(frecuencias1[idx_pos], magnitudes_db[idx_pos], linewidth=2.5, color='#d62728')
ax4.fill_between(frecuencias1[idx_pos], magnitudes_db[idx_pos], alpha=0.3, color='#d62728')
ax4.axvline(x=f1, color='red', linestyle='--', linewidth=2.5)
ax4.set_title("Espectro en Escala Logarítmica (dB)", fontsize=13, fontweight='bold')
ax4.set_xlabel("Frecuencia (Hz)", fontsize=11, fontweight='bold')
ax4.set_ylabel("Magnitud (dB)", fontsize=11, fontweight='bold')
ax4.grid(True, alpha=0.3, linestyle='--')
ax4.set_xlim(0, 100)

# Espectro de Fase
ax5 = fig1.add_subplot(gs1[2, 1])
ax5.plot(frecuencias1[idx_pos][:100], fase1[idx_pos][:100], linewidth=2, color='#9467bd', marker='s', markersize=3)
ax5.set_title("Espectro de Fase", fontsize=13, fontweight='bold')
ax5.set_xlabel("Frecuencia (Hz)", fontsize=11, fontweight='bold')
ax5.set_ylabel("Fase (radianes)", fontsize=11, fontweight='bold')
ax5.grid(True, alpha=0.3, linestyle='--')
ax5.set_xlim(0, 100)

plt.suptitle("Aplicación de FFT: Señal Senoidal Simple", fontsize=16, fontweight='bold', y=0.995)
plt.savefig('fft_ejemplo1_senal_simple.png', dpi=150, bbox_inches='tight', facecolor='white')
print("\n Gráfica 1 guardada: fft_ejemplo1_senal_simple.png")
plt.show(block=False)
plt.pause(1)

# ==================== EJEMPLO 2: FFT DE SEÑAL COMPUESTA ====================
print("\n" + "="*70)
print("EJEMPLO 2: FFT de Señal Compuesta (5 Hz + 15 Hz + 25 Hz)")
print("="*70)

# Crear señal compuesta
senal2 = (1.0 * np.sin(2 * np.pi * 5 * t) + 
          0.7 * np.sin(2 * np.pi * 15 * t) + 
          0.5 * np.sin(2 * np.pi * 25 * t))

espectro2 = fft(senal2)
magnitudes2 = np.abs(espectro2) / len(senal2)
frecuencias2 = fftfreq(len(senal2), 1/fs)

print(f"\nSignal Composition:")
print(f"  • Componente 1: 5 Hz (Amplitud: 1.0)")
print(f"  • Componente 2: 15 Hz (Amplitud: 0.7)")
print(f"  • Componente 3: 25 Hz (Amplitud: 0.5)")

# GRÁFICA 2: SEÑAL COMPUESTA Y SU FFT
fig2 = plt.figure(figsize=(16, 12))
gs2 = fig2.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

# Dominio del tiempo (completo)
ax6 = fig2.add_subplot(gs2[0, :2])
ax6.plot(t, senal2, linewidth=2, color='#1f77b4', label='Señal Compuesta')
ax6.fill_between(t, senal2, alpha=0.2, color='#1f77b4')
ax6.set_title("Dominio del Tiempo: Señal Compuesta", fontsize=14, fontweight='bold')
ax6.set_xlabel("Tiempo (s)", fontsize=11, fontweight='bold')
ax6.set_ylabel("Amplitud", fontsize=11, fontweight='bold')
ax6.grid(True, alpha=0.3, linestyle='--')
ax6.legend(fontsize=11)

# Zoom en 300ms
ax7 = fig2.add_subplot(gs2[0, 2])
ax7.plot(t[:300], senal2[:300], linewidth=2.5, color='#ff7f0e', marker='o', markersize=3)
ax7.set_title("Zoom (0-0.3s)", fontsize=12, fontweight='bold')
ax7.set_xlabel("Tiempo (s)", fontsize=10, fontweight='bold')
ax7.set_ylabel("Amplitud", fontsize=10, fontweight='bold')
ax7.grid(True, alpha=0.3, linestyle='--')

# Componentes individuales
ax8 = fig2.add_subplot(gs2[1, 0])
c1 = 1.0 * np.sin(2 * np.pi * 5 * t)
ax8.plot(t[:300], c1[:300], linewidth=2.5, color='#2ca02c', label='5 Hz')
ax8.set_title("Componente 1: 5 Hz", fontsize=12, fontweight='bold')
ax8.set_ylabel("Amplitud", fontsize=10, fontweight='bold')
ax8.grid(True, alpha=0.3, linestyle='--')
ax8.legend(fontsize=10)

ax9 = fig2.add_subplot(gs2[1, 1])
c2 = 0.7 * np.sin(2 * np.pi * 15 * t)
ax9.plot(t[:300], c2[:300], linewidth=2.5, color='#d62728', label='15 Hz')
ax9.set_title("Componente 2: 15 Hz", fontsize=12, fontweight='bold')
ax9.grid(True, alpha=0.3, linestyle='--')
ax9.legend(fontsize=10)

ax10 = fig2.add_subplot(gs2[1, 2])
c3 = 0.5 * np.sin(2 * np.pi * 25 * t)
ax10.plot(t[:300], c3[:300], linewidth=2.5, color='#8c564b', label='25 Hz')
ax10.set_title("Componente 3: 25 Hz", fontsize=12, fontweight='bold')
ax10.grid(True, alpha=0.3, linestyle='--')
ax10.legend(fontsize=10)

# Espectro de magnitud (CORREGIDO)
ax11 = fig2.add_subplot(gs2[2, :2])
idx_pos2 = frecuencias2 >= 0
# Usar vlines en lugar de stem para evitar problemas de formato
ax11.vlines(frecuencias2[idx_pos2], 0, magnitudes2[idx_pos2], colors='#1f77b4', linewidth=2)
ax11.plot(frecuencias2[idx_pos2], magnitudes2[idx_pos2], 'o', color='#1f77b4', markersize=6)
ax11.axvline(x=5, color='green', linestyle='--', alpha=0.7, linewidth=2.5, label='5 Hz')
ax11.axvline(x=15, color='red', linestyle='--', alpha=0.7, linewidth=2.5, label='15 Hz')
ax11.axvline(x=25, color='brown', linestyle='--', alpha=0.7, linewidth=2.5, label='25 Hz')
ax11.set_title("Espectro FFT: Identifica las 3 Componentes", fontsize=13, fontweight='bold')
ax11.set_xlabel("Frecuencia (Hz)", fontsize=11, fontweight='bold')
ax11.set_ylabel("Magnitud", fontsize=11, fontweight='bold')
ax11.grid(True, alpha=0.3, linestyle='--', axis='y')
ax11.set_xlim(0, 100)
ax11.legend(fontsize=11, loc='upper right')

# Información de las componentes
ax12 = fig2.add_subplot(gs2[2, 2])
ax12.axis('off')

info_text2 = """
 ANÁLISIS FFT

Componentes Detectadas:

  5 Hz
   Magnitud: 0.5000
   Amplitud: 1.0
   
  15 Hz
   Magnitud: 0.3500
   Amplitud: 0.7
   
  25 Hz
   Magnitud: 0.2500
   Amplitud: 0.5

 La FFT descompone la
   señal en sus frecuencias
   componentes.
"""

ax12.text(0.05, 0.95, info_text2, transform=ax12.transAxes, fontsize=10,
        verticalalignment='top', fontfamily='monospace', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85, pad=1, 
                  edgecolor='black', linewidth=2))

plt.suptitle("Aplicación de FFT: Descomposición de Señal Compuesta", fontsize=16, fontweight='bold', y=0.995)
plt.savefig('fft_ejemplo2_senal_compuesta.png', dpi=150, bbox_inches='tight', facecolor='white')
print("\n Gráfica 2 guardada: fft_ejemplo2_senal_compuesta.png")
plt.show(block=False)
plt.pause(1)

# ==================== EJEMPLO 3: FFT CON RUIDO ====================
print("\n" + "="*70)
print("EJEMPLO 3: FFT de Señal con Ruido (Filtrado)")
print("="*70)

np.random.seed(42)
senal_limpia3 = np.sin(2 * np.pi * 20 * t)
ruido3 = 0.6 * np.random.randn(len(t))
senal3 = senal_limpia3 + ruido3

espectro3 = fft(senal3)
magnitudes3 = np.abs(espectro3) / len(senal3)
frecuencias3 = fftfreq(len(senal3), 1/fs)

print(f"\nSignal Properties:")
print(f"  • Señal: 20 Hz")
print(f"  • Ruido Gaussiano: 0.6 (amplitud)")

# GRÁFICA 3: RUIDO Y FFT
fig3 = plt.figure(figsize=(16, 10))
gs3 = fig3.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

# Señal limpia
ax13 = fig3.add_subplot(gs3[0, 0])
ax13.plot(t[:300], senal_limpia3[:300], linewidth=2.5, color='#2ca02c', label='Señal Limpia (20 Hz)')
ax13.set_title("Señal Limpia: 20 Hz", fontsize=12, fontweight='bold')
ax13.set_ylabel("Amplitud", fontsize=11, fontweight='bold')
ax13.grid(True, alpha=0.3, linestyle='--')
ax13.legend(fontsize=10)

# Ruido
ax14 = fig3.add_subplot(gs3[0, 1])
ax14.plot(t[:300], ruido3[:300], linewidth=0.8, color='#d62728', label='Ruido Gaussiano')
ax14.set_title("Ruido: Gaussiano (σ=0.6)", fontsize=12, fontweight='bold')
ax14.set_ylabel("Amplitud", fontsize=11, fontweight='bold')
ax14.grid(True, alpha=0.3, linestyle='--')
ax14.legend(fontsize=10)

# Señal con ruido (tiempo completo)
ax15 = fig3.add_subplot(gs3[1, :])
ax15.plot(t, senal3, linewidth=1.5, color='#1f77b4', alpha=0.8, label='Señal + Ruido')
ax15.set_title("Dominio del Tiempo: Señal con Ruido", fontsize=13, fontweight='bold')
ax15.set_xlabel("Tiempo (s)", fontsize=11, fontweight='bold')
ax15.set_ylabel("Amplitud", fontsize=11, fontweight='bold')
ax15.grid(True, alpha=0.3, linestyle='--')
ax15.legend(fontsize=11)

# FFT de la señal con ruido (CORREGIDO)
ax16 = fig3.add_subplot(gs3[2, :])
idx_pos3 = frecuencias3 >= 0
ax16.plot(frecuencias3[idx_pos3], magnitudes3[idx_pos3], linewidth=2, color='#ff7f0e', label='Espectro')
ax16.fill_between(frecuencias3[idx_pos3], magnitudes3[idx_pos3], alpha=0.3, color='#ff7f0e')
ax16.axvline(x=20, color='red', linestyle='--', linewidth=2.5, label='Señal: 20 Hz')
ax16.set_title("FFT: La Señal se Identifica a Pesar del Ruido", fontsize=13, fontweight='bold')
ax16.set_xlabel("Frecuencia (Hz)", fontsize=11, fontweight='bold')
ax16.set_ylabel("Magnitud", fontsize=11, fontweight='bold')
ax16.grid(True, alpha=0.3, linestyle='--')
ax16.set_xlim(0, 150)
ax16.legend(fontsize=11, loc='upper right')

plt.suptitle("Aplicación de FFT: Detección de Señal en Ruido", fontsize=16, fontweight='bold', y=0.995)
plt.savefig('fft_ejemplo3_ruido.png', dpi=150, bbox_inches='tight', facecolor='white')
print("\n Gráfica 3 guardada: fft_ejemplo3_ruido.png")
plt.show(block=False)
plt.pause(1)

# ==================== EJEMPLO 4: APLICACIONES PRÁCTICAS ====================
print("\n" + "="*70)
print("EJEMPLO 4: Aplicaciones Prácticas de la FFT")
print("="*70)

# GRÁFICA 4: RESUMEN DE APLICACIONES
fig4 = plt.figure(figsize=(16, 12))
gs4 = fig4.add_gridspec(2, 2, hspace=0.35, wspace=0.3)

# Aplicación 1: Análisis de Audio
ax17 = fig4.add_subplot(gs4[0, 0])
# Simular nota musical (Do Mayor)
nota_do = (0.5 * np.sin(2 * np.pi * 262 * t) +  # Do (C4)
           0.3 * np.sin(2 * np.pi * 329 * t) +  # Mi (E4)
           0.2 * np.sin(2 * np.pi * 392 * t))   # Sol (G4)

ax17.plot(t[:200], nota_do[:200], linewidth=2, color='#1f77b4')
ax17.set_title("🎵 Aplicación 1: Análisis de Audio (Acorde Do Mayor)", fontsize=12, fontweight='bold')
ax17.set_xlabel("Tiempo (s)", fontsize=11, fontweight='bold')
ax17.set_ylabel("Amplitud", fontsize=11, fontweight='bold')
ax17.grid(True, alpha=0.3, linestyle='--')

# FFT del acorde (CORREGIDO)
ax18 = fig4.add_subplot(gs4[0, 1])
espectro_audio = fft(nota_do)
mag_audio = np.abs(espectro_audio) / len(nota_do)
freq_audio = fftfreq(len(nota_do), 1/fs)
idx_audio = freq_audio >= 0

ax18.vlines(freq_audio[idx_audio], 0, mag_audio[idx_audio], colors='#2ca02c', linewidth=1.5)
ax18.plot(freq_audio[idx_audio], mag_audio[idx_audio], 'o', color='#2ca02c', markersize=5)
ax18.axvline(x=262, color='red', linestyle='--', alpha=0.7, linewidth=2)
ax18.axvline(x=329, color='blue', linestyle='--', alpha=0.7, linewidth=2)
ax18.axvline(x=392, color='purple', linestyle='--', alpha=0.7, linewidth=2)
ax18.set_title("FFT del Acorde: Notas Identificadas", fontsize=12, fontweight='bold')
ax18.set_xlabel("Frecuencia (Hz)", fontsize=11, fontweight='bold')
ax18.set_ylabel("Magnitud", fontsize=11, fontweight='bold')
ax18.grid(True, alpha=0.3, linestyle='--', axis='y')
ax18.set_xlim(0, 500)

# Aplicación 2: Análisis de Imagen (Simplificado)
ax19 = fig4.add_subplot(gs4[1, 0])
# Simular componentes de una imagen
imagen_sim = (1.0 * np.sin(2 * np.pi * 3 * t) +   # Baja frecuencia (estructura)
              0.5 * np.sin(2 * np.pi * 10 * t) +  # Media frecuencia (detalles)
              0.2 * np.sin(2 * np.pi * 50 * t))   # Alta frecuencia (ruido)

ax19.plot(t, imagen_sim, linewidth=1.5, color='#ff7f0e')
ax19.set_title(" Aplicación 2: Análisis de Imagen (Componentes)", fontsize=12, fontweight='bold')
ax19.set_xlabel("Tiempo (s)", fontsize=11, fontweight='bold')
ax19.set_ylabel("Intensidad", fontsize=11, fontweight='bold')
ax19.grid(True, alpha=0.3, linestyle='--')

# FFT de la imagen (CORREGIDO)
ax20 = fig4.add_subplot(gs4[1, 1])
espectro_img = fft(imagen_sim)
mag_img = np.abs(espectro_img) / len(imagen_sim)
freq_img = fftfreq(len(imagen_sim), 1/fs)
idx_img = freq_img >= 0

ax20.plot(freq_img[idx_img], mag_img[idx_img], linewidth=2.5, color='#d62728', marker='o', markersize=4)
ax20.fill_between(freq_img[idx_img], mag_img[idx_img], alpha=0.3, color='#d62728')
ax20.set_title("FFT: Separación de Componentes de Frecuencia", fontsize=12, fontweight='bold')
ax20.set_xlabel("Frecuencia (Hz)", fontsize=11, fontweight='bold')
ax20.set_ylabel("Magnitud", fontsize=11, fontweight='bold')
ax20.grid(True, alpha=0.3, linestyle='--')
ax20.set_xlim(0, 150)

plt.suptitle("Aplicaciones Prácticas de la FFT", fontsize=16, fontweight='bold', y=0.995)
plt.savefig('fft_aplicaciones_practicas.png', dpi=150, bbox_inches='tight', facecolor='white')
print("\n Gráfica 4 guardada: fft_aplicaciones_practicas.png")
plt.show(block=False)
plt.pause(1)

# ==================== RESUMEN FINAL ====================
print("\n" + "="*70)
print(" SCRIPT DE APLICACIÓN FFT COMPLETADO")
print("="*70)
print("""
 ARCHIVOS GENERADOS:
   1. fft_ejemplo1_senal_simple.png
   2. fft_ejemplo2_senal_compuesta.png
   3. fft_ejemplo3_ruido.png
   4. fft_aplicaciones_practicas.png

 APLICACIONES DE LA FFT MOSTRADAS:

 ANÁLISIS ESPECTRAL
   • Identificar componentes de frecuencia
   • Detectar periodicidad en datos
   • Análisis armónico

 PROCESAMIENTO DE SEÑALES
   • Filtrado de ruido
   • Compresión de datos
   • Detección de anomalías

 ANÁLISIS DE AUDIO
   • Identificación de notas musicales
   • Análisis de calidad de sonido
   • Síntesis de audio

 PROCESAMIENTO DE IMÁGENES
   • Compresión (JPEG)
   • Filtrado de ruido
   • Detección de bordes

 ANÁLISIS MÉDICO
   • EEG (electroencefalograma)
   • ECG (electrocardiograma)
   • Detección de patrones anormales

 VENTAJAS DE LA FFT:
   ✓ Algoritmo O(n log n) muy eficiente
   ✓ Funciona solo con potencias de 2
   ✓ Revela información oculta en señales
   ✓ Base para muchos filtros digitales
   ✓ Esencial en procesamiento de señales moderno

 FÓRMULAS CLAVE:
   • FFT: X(k) = Σ x(n) × e^(-j2πkn/N)
   • Magnitud: |X(f)| = √(Re² + Im²)
   • Fase: ∠X(f) = arctan(Im/Re)
   • Resolución: Δf = fs/N
""")

plt.show()