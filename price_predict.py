import numpy as np
import matplotlib.pyplot as plt 
from matplotlib.animation import FuncAnimation

year= np.loadtxt("/home/nx/下载/price/x.txt")
price= np.loadtxt("/home/nx/下载/price/y.txt")
price = price.reshape(-1,1)


year = np.concatenate(
     [np.ones((year.shape[0],1)), year.reshape(-1,1)],
     axis=1
 )

#print(year)
#print(price)

def method_one(year, price):
    # 解析解
    # 设参数为theta
    theta_pricision = np.linalg.inv(year.T.dot(year)).dot(year.T).dot(price)
    return theta_pricision

def method_two(year, price,theta):
    # 梯度下降法   
    # 初始化参数
    #lamda = 0.0001 体现了输入归一话的用处
    lamda = 1e-8
    loss= 1.0/year.shape[0]*(year.dot(theta)-price).T.dot(year.dot(theta)-price)
    theta=theta-lamda*2/year.shape[0]*(year.T.dot(year).dot(theta)-year.T.dot(price))
    return  theta,loss


def plot_method_one(theta):
    """只画方法一的结果。"""
    prediction = year @ theta
    x = year[:, 1]

    plt.figure(figsize=(7, 5))
    plt.scatter(x, price, color="blue", label="data")
    plt.plot(x, prediction, color="red", label="method one")
    plt.xlabel("year")
    plt.ylabel("price")
    plt.title("Method One")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


def plot_method_two(theta_history, loss_history):
    """方法二的动画：左边更新 loss，右边替换当前回归直线。
    """
    x = year[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    loss_values = np.asarray(loss_history, dtype=float)
    prediction_values = np.concatenate(
        [(year @ theta).ravel() for theta in theta_history]
    )

    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, max(loss_values[0], 1e-12) * 1.05)
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("MSE loss")
    axes[0].set_title("Loss during gradient descent")
    axes[0].grid(alpha=0.3)
    loss_line, = axes[0].plot([], [], color="purple")

    # 右图始终只保留当前这一条回归线。
    axes[1].scatter(x, price.ravel(), color="black", label="data")
    axes[1].set_xlim(x.min(), x.max())
    initial_prediction = prediction_values[: len(x)]
    initial_y_min = min(price.min(), initial_prediction.min())
    initial_y_max = max(price.max(), initial_prediction.max())
    initial_y_margin = max((initial_y_max - initial_y_min) * 0.05, 0.1)
    axes[1].set_ylim(
        initial_y_min - initial_y_margin,
        initial_y_max + initial_y_margin,
    )
    regression_line, = axes[1].plot([], [], color="green", label="current fit")

    axes[1].set_xlabel("year")
    axes[1].set_ylabel("price")
    axes[1].set_title("Regression line, iteration 0")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()

    def update(frame):
        current_iterations = np.arange(frame + 1)
        current_losses = loss_values[: frame + 1]
        current_prediction = prediction_values[frame * len(x):(frame + 1) * len(x)]

        loss_line.set_data(current_iterations, current_losses)
        regression_line.set_data(x, current_prediction)

        # 左图坐标轴随当前已经显示的 loss 自动调整。
        axes[0].set_xlim(0, max(frame, 1))
        loss_min = current_losses.min()
        loss_max = current_losses.max()
        loss_margin = max((loss_max - loss_min) * 0.05, 1e-8)
        axes[0].set_ylim(
            max(0, loss_min - loss_margin),
            loss_max + loss_margin,
        )

        # 右图纵轴随当前回归线和数据点自动调整。
        current_y_min = min(price.min(), current_prediction.min())
        current_y_max = max(price.max(), current_prediction.max())
        y_margin = max((current_y_max - current_y_min) * 0.05, 0.1)
        axes[1].set_ylim(
            current_y_min - y_margin,
            current_y_max + y_margin,
        )

        axes[0].set_title(f"Loss during gradient descent (iteration {frame})")
        axes[1].set_title(f"Regression line, iteration {frame}")
        return loss_line, regression_line

    animation = FuncAnimation(
        fig,
        update,
        frames=len(theta_history),
        interval=20,
        blit=False,
        repeat=False,
    )
    plt.show()
    return animation


# 现在只运行方法一，方便先检查方法一是否正确。
theta_one = method_one(year, price)
#print("解析解参数theta", theta_one)
plot_method_one(theta_one)
print("解析解预测2014年的房价", np.array([1,2014]).dot(theta_one))
# 方法二的迭代过程：保存每一次迭代，供动画逐帧更新。
theta_two = theta_one+np.array([[0.1],[0.1]])
#theta_two = np.zeros((2, 1))
theta_history = [theta_two.copy()]
loss_history = [float(np.mean((year @ theta_two - price) ** 2))]

for i in range(1000):
    theta_two, _ = method_two(year, price, theta_two)
    if theta_history[-1] is not None and np.allclose(theta_two, theta_history[-1], atol=1e-8):
        break   
    theta_history.append(theta_two.copy())
    loss_history.append(float(np.mean((year @ theta_two - price) ** 2)))

method_two_animation = plot_method_two(theta_history, loss_history)
print("梯度下降预测2014年的房价", np.array([1,2014]).dot(theta_two))

