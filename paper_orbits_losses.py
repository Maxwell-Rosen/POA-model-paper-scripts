import numpy as np
import matplotlib.pyplot as plt
import matplotlib

def B_mag(x):
  a = 1
  b = 3
  return np.exp(-b*(x-a)**2) + np.exp(-b*(x+a)**2)

mu = 1
m = 1

x_domain = 2.0
x_trapped = 1.0

num_points = 100000

H_top = 1.3
x_top = np.linspace(-x_domain, x_domain, num_points)
vpar_top = np.sqrt(2 / m * (H_top - mu * B_mag(x_top)))
vpar_top[np.isnan(vpar_top)] = 0

H_top_1 = 1.6
x_top_1 = np.linspace(-x_domain, x_domain, num_points)
vpar_top_1 = np.sqrt(2 / m * (H_top_1 - mu * B_mag(x_top_1)))
vpar_top_1[np.isnan(vpar_top_1)] = 0

H_separatrix = 1.0
x_separatrix = np.linspace(-x_domain, x_domain, num_points)
vpar_separatrix = np.sqrt(2 / m * (H_separatrix - mu * B_mag(x_separatrix)))

H_bottom = 0.7
x_bottom = np.linspace(-x_trapped, x_trapped, num_points)
vpar_bottom = np.sqrt(2 / m * (H_bottom - mu * B_mag(x_bottom)))
# vpar_bottom[np.isnan(vpar_bottom)] = 0

H_bottom_1 = 0.4
x_bottom_1 = np.linspace(-x_trapped, x_trapped, num_points)
vpar_bottom_1 = np.sqrt(2 / m * (H_bottom_1 - mu * B_mag(x_bottom_1)))
# vpar_bottom_1[np.isnan(vpar_bottom_1)] = 0

# x_bottom = np.linspace(-x_v0_bottom, x_v0_bottom, num_points)
# vpar_bottom = np.sqrt(2 / m * (H_bottom - mu * B_mag(x_bottom)))

# x_bottom_1 = np.linspace(-x_v0_bottom_1, x_v0_bottom_1, num_points)
# vpar_bottom_1 = np.sqrt(2 / m * (H_bottom_1 - mu * B_mag(x_bottom_1)))
# vpar_bottom_1[np.isnan(vpar_bottom_1)] = 0

# x_bottom_2 = np.linspace(-x_v0_bottom_2, x_v0_bottom_2, num_points)
# vpar_bottom_2 = np.sqrt(2 / m * (H_bottom_2 - mu * B_mag(x_bottom_2)))
# vpar_bottom_2[np.isnan(vpar_bottom_2)] = 0

# x_bottom_3 = np.linspace(-x_v0_bottom_3, x_v0_bottom_3, num_points)
# vpar_bottom_3 = np.sqrt(2 / m * (H_bottom_3 - mu * B_mag(x_bottom_3)))
# vpar_bottom_3[np.isnan(vpar_bottom_3)] = 0

# x_bottom_4 = np.linspace(-x_v0_bottom_4, x_v0_bottom_4, num_points)
# vpar_bottom_4 = np.sqrt(2 / m * (H_bottom_4 - mu * B_mag(x_bottom_4)))
# vpar_bottom_4[np.isnan(vpar_bottom_4)] = 0

matplotlib.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.size': 18,
    'axes.titlesize': 18,
    'axes.labelsize': 18,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
})



plt.figure(figsize=(10, 4))
axis_fontsize = 16
title_fontsize = 20
# plt.subplot(1, 2, 1)

#440154 (dark purple)

#31688e (blue-cyan)

#35b779 (green-teal)

#fde725 (yellow)



plt.plot(x_top, vpar_top, '-', color='#31688e')
plt.plot(x_top, -vpar_top, '-', color='#31688e')

plt.plot(x_top_1, vpar_top_1, '-', color='#35b779')
plt.plot(x_top_1, -vpar_top_1, '-', color='#35b779')

plt.plot(x_separatrix, vpar_separatrix, 'k--')
plt.plot(x_separatrix, -vpar_separatrix, 'k--')

plt.plot(x_bottom, vpar_bottom, '-', color='#440154')
plt.plot(x_bottom, -vpar_bottom, '-', color='#440154')
# Make a line at the first value of vpar_bottom that isn't nan to connect the two curves
vpar_bottom_positive = vpar_bottom[vpar_bottom > 0]
x_bottom_positive = x_bottom[vpar_bottom > 0]
plt.plot([x_bottom_positive[0], x_bottom_positive[0]], [-vpar_bottom_positive[0], vpar_bottom_positive[0]], '-', color='#440154')
plt.plot([x_bottom_positive[-1], x_bottom_positive[-1]], [-vpar_bottom_positive[-1], vpar_bottom_positive[-1]], '-', color='#440154')

plt.plot(x_bottom_1, vpar_bottom_1, '-', color="#a91e47")
plt.plot(x_bottom_1, -vpar_bottom_1, '-', color='#a91e47')
vpar_bottom_1_positive = vpar_bottom_1[vpar_bottom_1 > 0]
x_bottom_1_positive = x_bottom_1[vpar_bottom_1 > 0]
plt.plot([x_bottom_1_positive[0], x_bottom_1_positive[0]], [-vpar_bottom_1_positive[0], vpar_bottom_1_positive[0]], '-', color='#a91e47')
plt.plot([x_bottom_1_positive[-1], x_bottom_1_positive[-1]], [-vpar_bottom_1_positive[-1], vpar_bottom_1_positive[-1]], '-', color='#a91e47')


plt.text(0, vpar_top[len(x_top)//2]+0.3, r'Transit trajectory', fontsize=title_fontsize, ha='center', color='#35b779')

plt.text(0, 0, r'\begin{center}Orbit\\trajectory\end{center}', fontsize=title_fontsize, ha='center', va='center', color='#a91e47')

plt.text(1.05, -0.1, r'Orbit/transit separatrix', fontsize=axis_fontsize, rotation=25, color='k')

# Place a dot and label at x=0, y = vpar_top[len(x_top)//2]
# plt.plot(0, vpar_top[len(x_top)//2], 'ko')
# plt.text(0.02, vpar_top[len(x_top)//2]-0.06, r'$f_{t1}$')


# plt.plot(1.5, vpar_top[len(x_top)//8], 'ko')
# plt.text(1.5 -0.15, vpar_top[len(x_top)//8]+0.25, r'$f_{t2}$')

# plt.plot(0, vpar_bottom[len(x_top)//2], 'ko')
# plt.text(0.02, vpar_bottom[len(x_top)//2]-0.25, r'$f_{o1}$')

# plt.plot(x_bottom[len(x_bottom)//8*6], -vpar_bottom[len(x_bottom)//8*6], 'ko')
# plt.text(x_bottom[len(x_bottom)//8*6] - 0.10, -vpar_bottom[len(x_bottom)//8*6]+0.13, r'$f_{o2}$')

# plt.plot(-x_bottom[len(x_bottom)//8*6], -vpar_bottom[len(x_bottom)//8*6], 'ko')
# plt.text(-x_bottom[len(x_bottom)//8*6] - 0.02, -vpar_bottom[len(x_bottom)//8*6]+0.13, r'$f_{o3}$')

plt.xlim(-2, 2)
plt.ylim(-1.9, 1.9)

# Hide x and y ticks and numbers
plt.xticks([])
plt.yticks([])


# Add custom arrow axes
arrow_props = dict(arrowstyle='->', lw=2.5, color='black')

# X-axis arrow configuration
x_arrow_y_loc = -1.9  # Y location of the horizontal arrow
x_arrow_width = 1.3   # Width of the x-axis arrow (from -1.8 to 1.8)
x_arrow_start = -x_arrow_width/2
x_arrow_end = x_arrow_width/2

plt.annotate('', xy=(x_arrow_end, x_arrow_y_loc), xytext=(x_arrow_start, x_arrow_y_loc),
            arrowprops=arrow_props)
plt.text(0, x_arrow_y_loc - 0.35, r'$z$', fontsize=18, ha='center')

# Y-axis arrow configuration
y_arrow_x_loc = -2  # X location of the vertical arrow
y_arrow_height = 2  # Height of the y-axis arrow (from -1.8 to 1.7)
y_arrow_start = -y_arrow_height/2
y_arrow_end = y_arrow_height/2

plt.annotate('', xy=(y_arrow_x_loc, y_arrow_end), xytext=(y_arrow_x_loc, y_arrow_start),
            arrowprops=arrow_props)
plt.text(y_arrow_x_loc - 0.15, 0, r'$v_{\parallel}$', fontsize=18, ha='center')

# Remove boarder
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.gca().spines['left'].set_visible(False)
plt.gca().spines['bottom'].set_visible(False)


plt.tight_layout()
plt.savefig('../orbits-losses.pdf', format='pdf')
plt.close()