import numpy as np
import matplotlib.pyplot as plt 

year= np.loadtxt("/home/nx/下载/price/x.txt")
price= np.loadtxt("/home/nx/下载/price/y.txt")

year = np.concatenate(
     [np.ones((year.shape[0],1)), year.reshape(-1,1)],
     axis=1
 )



print(year)
print(price)

def method_one(year, price):
    # 解析解
    # 设参数为theta
    theta_pricision = np.linalg.inv(year.T.dot(year)).dot(year.T).dot(price)
    return theta_pricision

def method_two(year, price):
    # 梯度下降法    
    loss=(year.dot(theta)-price)
    theta=theta-loss
    return  


def plot_results(theta_one, theta_two):
    """左图画方法一，右图画方法二。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # year 的第 0 列是 1，第 1 列才是原始年份。
    x = year[:, 1]
    x_line = np.linspace(x.min(), x.max(), 200)
    x_line_with_one = np.column_stack(
        [np.ones(x_line.shape[0]), x_line]
    )

    # 每一行都在计算 theta.T @ [1, x]。
    y_line_one = x_line_with_one @ theta_one
    y_line_two = x_line_with_one @ theta_two

    axes[0].scatter(x, price, color="blue", label="data")
    axes[0].plot(x_line, y_line_one, color="red", label="method one")
    axes[0].set_title("Method One")

    axes[1].scatter(x, price, color="blue", label="data")
    axes[1].plot(x_line, y_line_two, color="green", label="method two")
    axes[1].set_title("Method Two")

    for ax in axes:
        ax.set_xlabel("year")
        ax.set_ylabel("price")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# 等你实现好 method_two() 后，再用下面三行调用：
theta_one = method_one()
# theta_two = method_two()
plot_results(theta_one, theta_two)
