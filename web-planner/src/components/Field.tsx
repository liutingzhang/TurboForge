import { Form } from 'antd';
import type { ReactNode } from 'react';

interface FieldProps {
  label: string;
  required?: boolean;
  tooltip?: string;
  extra?: ReactNode;
  children: ReactNode;
}

// Every field states plainly whether it is required or optional, so the user
// never has to guess what a control expects.
export default function Field({ label, required = false, tooltip, extra, children }: FieldProps) {
  return (
    <Form.Item
      className="field"
      required={required}
      tooltip={tooltip}
      extra={extra ? <span className="field-extra">{extra}</span> : undefined}
      label={
        <span className="field-label">
          {label}
          <span className={required ? 'req is-required' : 'req is-optional'}>{required ? '必填' : '可选'}</span>
        </span>
      }
    >
      {children}
    </Form.Item>
  );
}
