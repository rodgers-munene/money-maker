import sqlite3
import pandas as pd

def view_experiences():
    print("\n🔍 Accessing RL Experience Database...")
    
    try:
        conn = sqlite3.connect('rl_experience.db')
        
        # 🚨 NEW: Added open_price and close_price to the query
        query = "SELECT ticket, symbol, action, confidence, open_price, close_price, reward, timestamp FROM experiences"
        df = pd.read_sql_query(query, conn)
        
        if df.empty:
            print("\n📭 The database is currently empty.")
            print("Waiting for MetaTrader to open and close its first trade!")
        else:
            print(f"\n✅ Total Experiences Logged: {len(df)}\n")
            
            # Format the output for the terminal
            df['action'] = df['action'].map({1: 'BUY', -1: 'SELL', 0: 'HOLD'})
            
            # Format prices to 5 decimal places, showing '---' if not set yet
            df['open_price'] = df['open_price'].apply(lambda x: f"{x:.5f}" if pd.notnull(x) else "---")
            df['close_price'] = df['close_price'].apply(lambda x: f"{x:.5f}" if pd.notnull(x) else "---")
            
            df['reward'] = df['reward'].fillna('PENDING...')
            
            # Print the clean dataframe
            print(df.to_string(index=False))
            
    except sqlite3.OperationalError:
        print("\n❌ Error: Cannot find 'rl_experience.db'.")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
    finally:
        if 'conn' in locals():
            conn.close()
            
if __name__ == "__main__":
    view_experiences()